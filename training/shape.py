"""Screen changes on retired prompts with identical m4 and n5 controls."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import phase, phase_audit, phase_select, tournament as t
else:
    import phase, phase_audit, phase_select, tournament as t


def verify(work):
    phase.verify(work)
    models = t.load(t.HERE, "phase-selection")["sha256"]
    for name, expected in models.items():
        if sha256((work / "out" / (name + ".json")).read_bytes()).hexdigest() != expected:
            raise ValueError("Wrong retained model " + name)
    return models


def prompts(names, split=0):
    # Partition the entire retired panel. Keep the hardest cluster cases
    # in the initial screen and another 24 texts for cross-checks.
    indices = set(range(0, 24, 2)) | {24+i for i in (0, 2, 5, 7, 8, 9, 12, 13, 15, 16, 19, 21)}
    return [dict(index=i, set=group, text=text, names=names)
            for i, (group, text) in enumerate(phase_audit.manifest()) if (i not in indices) == split]


def ranking(rows, names):
    words = sum(len(r["text"].split()) for r in rows)
    quality = phase.means(rows)
    result = []
    for name in names:
        bounded, _, raw, chars = phase.lab.cost(rows, name)
        result.append(dict(id=name, words=words, bounded=bounded, raw=raw,
                           characters=chars, utmos=quality[name]))
    return result


EXTRA = ("dispersion", "cycle", "flow", "diction", "guide", "voicing", "ranges", "broad", "edges", "cues", "weights")
SECOND = ("duel", "combine", "localized")


def development_cases(lane):
    configs = json.loads(subprocess.check_output(["node", "shape-render.mjs", "grid"], cwd=t.HERE))[lane]
    if lane in EXTRA:
        names = ["m4", "k4", "rp2", *configs] if lane == "voicing" else ["m4", "k4", *configs]
        if lane in ("dispersion", "cycle", "flow"):
            names = ["m4", "sm2", *configs]
        if lane == "diction":
            names = ["m4", "rp2", "sm2", *configs]
        if lane == "guide":
            names = ["m4", "k4", "rp2", "uv2", *configs]
        cases = sorted(prompts(names) + prompts(names, 1), key=lambda r: r["index"])
    else:
        names = ["m4", "n5", *configs]
        cases = prompts(names, lane in SECOND)
    return configs, cases


def development_report(configs, rows):
    scores = t.summarize(rows, baseline="m4")
    candidates = ranking(rows, rows[0]["heard"])
    quality = {r["id"]: r["utmos"] for r in candidates}
    best = phase_select.decision(candidates)
    return dict(rows=rows, configs=configs, scores=scores, quality=quality, candidates=candidates, best=best)


def develop(work, lane):
    configs, cases = development_cases(lane)
    rows = t.run(work, "develop", cases, renderer="shape-render.mjs")
    phase.rating(work, "develop", rows, range(len(rows)))
    report = development_report(configs, rows)
    print(lane, report["best"], report["candidates"], flush=True)
    return report


def main(work, lane):
    pins = verify(work)
    t.quality96.prefetch(work)
    if lane == "refine":
        t.command(sys.executable, "shape_train.py", work)
        pins["dynamic"] = sha256((work / "out/dynamic.json").read_bytes()).hexdigest()
    if lane in SECOND or lane in EXTRA:
        pins["dynamic"] = sha256((work / "out/dynamic.json").read_bytes()).hexdigest()
        if pins != t.load(t.HERE, "shape-shortlist")["sha256"]:
            raise ValueError("Unexpected fine-tune")
    if lane == "broad":
        t.command(sys.executable, "shape_broad.py", work)
        pins["broad-net"] = sha256((work / "out/broad-net.json").read_bytes()).hexdigest()
    t.command("node", "shape-smoke.mjs", work, lane)
    data = develop(work, lane)
    phase.save(work, lane, dict(models=pins, **data))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
