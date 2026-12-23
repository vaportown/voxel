"""Compare candidate families at fixed prompts, decoders, and quality settings."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys

if __package__:
    from . import lab, lab_quality, tournament as t
else:
    import lab, lab_quality, tournament as t

PARENTS = {
    "prior/w12.json": lab.INCUMBENT,
    "out/source.json": "f191867f110288a445d992a179922802078c6c9c9ec79ad73f2533d74a3a3ab2",
    "out/sources.json": "9a0a6259dada56ade89e8774bf1d01691e2eb534e50c345cf8d315813e4836aa",
    "cache/adapted.json": t.PINS["adapted.json"],
}


def verify(work):
    for file, digest in PARENTS.items():
        if sha256((work / file).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected parent artifact " + file)


def render(work, phase, rows):
    return t.run(work, phase, rows, renderer="phase-render.mjs")


def rating(work, phase, rows, indices):
    import numpy as np
    score = lab_quality.predictor(work)
    for i in indices:
        row = rows[i]
        row["quality"] = voices = {}
        for name in row["heard"]:
            pcm = np.fromfile(work / f"{phase}-{i}-{name}.f32", dtype="<f4")
            voices[name] = dict(utmos=score(lab_quality.wave16(pcm)), **lab_quality.dynamics(pcm))
    return means(rows)


def means(rows):
    pairs = [r["quality"] for r in rows if "quality" in r]
    if not pairs or any(set(r) != set(rows[0]["heard"]) for r in pairs):
        raise ValueError("Incomplete paired quality measurements")
    return {name: fmean(r[name]["utmos"] for r in pairs) for name in pairs[0]}


def prompts(names):
    ordinary = t.load(t.HERE, "unseen")[:12]
    targets = list(t.load(t.HERE, "lab-lines").values())
    return [dict(set="develop", index=i, text=text, names=names)
            for i, text in enumerate([r["text"] for r in ordinary] +
                                     [texts[i % 4] for i, texts in enumerate(targets)])]


def metrics(rows):
    quality = means(rows)
    scores = t.summarize(rows, baseline="d2")
    words = sum(len(r["text"].split()) for r in rows)
    ranks = {}
    for name in scores:
        bounded, _, raw, chars = lab.cost(rows, name)
        # One point on the predicted rating scale trades for 15 percentage
        # points of mean word error. Keep raw metrics alongside this ordering.
        ranks[name] = (bounded / (2 * words) - .15 * quality[name], raw, chars)
    return dict(quality=quality, scores=scores, ranks=ranks)


def develop(work, lane):
    configs = json.loads(subprocess.check_output(["node", "phase-render.mjs", "grid"], cwd=t.HERE))[lane]
    if lane == "wide":
        t.check(work / "cache")
        t.command(sys.executable, "phase_fit.py", work)
    rows = render(work, "develop", prompts(["d2", "incumbent", *configs]))
    rating(work, "develop", rows, range(0, len(rows), 2))
    result = metrics(rows)
    order = sorted(configs, key=result["ranks"].get)
    print(lane, "order", order, "quality", result["quality"], "rank", result["ranks"])
    return dict(**result, rows=rows, configs=configs, order=order)


def save(work, lane, data):
    data.update(commit=os.environ["GITHUB_SHA"], run=os.environ["GITHUB_RUN_ID"], parents=PARENTS)
    t.bench.save(work / "out" / (lane + ".json"), data)


def main(work, lane):
    verify(work)
    t.quality96.prefetch(work)
    save(work, lane, develop(work, lane))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
