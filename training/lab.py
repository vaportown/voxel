"""Search two model families in parallel and lock a challenger before new speech."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic

if __package__:
    from . import tournament as t, rescore
else:
    import tournament as t
    import rescore

FAMILIES = {
    "net": ("residual", "context", "weights"),
    "air": ("excitation", "differentiable", "spectrum"),
}
INCUMBENT = "6ad03c6fb6a13d6015c09787488b7043b8b01e4a2a827c9b2a391b837c0d7e2c"
SEED = 431


def run(work, phase, rows):
    return t.run(work, phase, rows, renderer="lab-render.mjs")


def choose(configs, lane):
    # Preserve each mechanism. Loss scales differ between the two trainers.
    sizes = 32 if lane == "net" else 8
    if Counter(c["family"] for c in configs.values()) != {k: sizes for k in FAMILIES[lane]}:
        raise ValueError("Incomplete candidate grid")
    if any(not math.isfinite(c["loss"]) for c in configs.values()):
        raise ValueError("Invalid development loss")
    rng = random.Random(SEED)
    selected = []
    for family in FAMILIES[lane]:
        ids = [n for n, c in configs.items() if c["family"] == family]
        rng.shuffle(ids)
        ids.sort(key=lambda n: configs[n]["loss"])
        selected.extend(ids[:3 if family == "excitation" else 2])
    explore = rng.sample(sorted(set(configs) - set(selected)), 8 - len(selected))
    return selected, explore


def cost(rows, name):
    """Bound the effect of runaway insertions only for selection. Report raw WER."""
    bounded = raw = misses = characters = 0
    for r in rows:
        ref = r["text"][:-1].lower()
        words = ref.split()
        for e in t.bench.ENGINES:
            text = r["heard"][name][e]
            errors = t.bench.recognize.distance(words, text.split())
            bounded += min(errors, len(words))
            raw += errors
            characters += t.bench.recognize.distance(ref, text)
            if "target" in r:
                misses += f" {r['target']} " not in f" {text} "
    return bounded, misses, raw, characters


def development(work, out, lane):
    start = monotonic()
    script, manifest = ("lab_fit.py", "variants") if lane == "net" else ("lab_source.py", "sources")
    t.command(sys.executable, script, work)
    seconds = monotonic() - start
    configs = t.load(out, manifest)
    keep, explore = choose(configs, lane)
    names = keep + explore
    # The 48 inspected items from the previous round are development material.
    # Use the same initial and final contexts in both jobs.
    prompts = [r for r in t.items("fresh", ["base", *names]) if r["index"] % 4 in (0, 3)]
    for r in prompts:
        r["set"] = "develop"
    rows = run(work, "develop", prompts)
    scores = t.summarize(rows)
    order = sorted(names, key=lambda n: cost(rows, n))
    print(lane, "fit seconds", seconds, "development ranking", order)
    return dict(fitSeconds=seconds, promoted=keep, exploration=explore, scores=scores,
                costs={n: cost(rows, n) for n in scores}, finalists=order[:2], rows=rows)


def restore(out, lane):
    data = t.load(out, lane)
    if data["commit"] != os.getenv("GITHUB_SHA"):
        raise ValueError("Mismatched lab revision")
    return data


def regress(work, out, lane):
    data = restore(out, lane)
    finalists = data["finalists"]
    if len(finalists) != 2 or len(set(finalists)) != 2:
        raise ValueError("Expected two finalists")
    sets = t.previous(work / "cache")
    all_rows = []
    for rows in sets.values():
        for i, row in enumerate(rows):
            row["names"] = finalists + (["base"] if i in (0, len(rows)//2, len(rows)-1) else [])
        all_rows.extend(rows)
    run(work, "regression", all_rows)
    scores = {k: t.summarize(rows) for k, rows in sets.items()}
    return dict(scores=scores, rows=all_rows, costs={n: cost(all_rows, n) for n in ["base", *finalists]})


def lock(out):
    ledger = []
    controls = []
    decisions = {}
    for lane, manifest in (("net", "variants"), ("air", "sources")):
        data, report = restore(out, lane), restore(out, "r"+lane)
        configs = t.load(out, manifest)
        keep, explore = choose(configs, lane)
        if keep != data["promoted"] or explore != data["exploration"]:
            raise ValueError("Mismatched acoustic promotion")
        controls.append([(r["text"], r["heard"]["base"]) for r in data["rows"] + report["rows"]])
        for name, cfg in configs.items():
            entry = dict(id=name, lane=lane, parameters=cfg, exploration=name in explore)
            if name in keep + explore:
                entry["development"] = data["costs"][name]
            if name in data["finalists"]:
                decisions[name] = entry["regression"] = cost(report["rows"], name)
            ledger.append(entry)
    if controls[0] != controls[1] or len(decisions) != 4:
        raise ValueError("Expected four finalists with identical control transcripts")
    winner = min(decisions, key=decisions.get)
    print("Locked", winner, decisions)
    t.bench.save(out / "locked.json", dict(winner=winner, costs=decisions, seed=SEED,
                                           parent=t.PINS["adapted.json"], ledger=ledger))
    return winner


def finish(work, out):
    if hashlib.sha256((work / "prior/w12.json").read_bytes()).hexdigest() != INCUMBENT:
        raise ValueError("Mismatched previous challenger")
    winner = lock(out)
    names = ["base", "classic", "incumbent", winner, "teacher"]
    pairs = [(word, text) for word, lines in t.load(t.HERE, "lab-lines").items() for text in lines]
    if len(pairs) != 48 or len(set(s for _, s in pairs)) != 48:
        raise ValueError("Expected 48 distinct final prompts")
    rows = run(work, "fresh", [dict(set="fresh", index=i, text=text, target=w, names=names)
                               for i, (w, text) in enumerate(pairs)])
    grouped = {n: {e: rescore.compare(rows, winner, n, e) for e in t.bench.ENGINES}
               for n in names if n != winner}
    return dict(winner=winner, scores=t.summarize(rows), paired=grouped, rows=rows)


def songs(work):
    cases = json.loads(subprocess.check_output(["node", "lab-render.mjs", "grid"], cwd=t.HERE))
    if len(cases) != 48 or len(set(r["text"] for r in cases)) != 12:
        raise ValueError("Expected twelve lyrics in four conditions")
    rows = run(work, "lyrics", cases)
    scores = t.summarize(rows)
    grouped = {n: {e: rescore.compare(rows, n, "song", e) for e in t.bench.ENGINES}
               for n in scores if n != "song"}
    return dict(scores=scores, paired=grouped, rows=rows)


def main(work, lane):
    out = work / "out"
    out.mkdir(exist_ok=True)
    if lane != "song":
        t.check(work / "cache")
    t.quality96.prefetch(work, reference=lane == "final")
    if lane in FAMILIES:
        result = development(work, out, lane)
    elif lane in ("rnet", "rair"):
        result = regress(work, out, lane[1:])
    elif lane == "final":
        result = finish(work, out)
    elif lane == "song":
        result = songs(work)
    else:
        raise ValueError("Invalid lab stage")
    result.update(commit=os.getenv("GITHUB_SHA"), run=os.getenv("GITHUB_RUN_ID"))
    t.bench.save(out / (lane + ".json"), result)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
