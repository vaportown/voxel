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


CONTEXT = "4350d0cc5fe380bf9748bafd7ade8212d838a1cea43df35fa127504805d05501"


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
            power = np.mean(np.lib.stride_tricks.sliding_window_view(pcm, 480)[::240] ** 2, axis=1)
            active = np.flatnonzero(power >= power.max() * 10 ** -4.2)
            voices[name]["activeSeconds"] = (int(active[-1] - active[0]) + 2) * .01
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
    if lane in ("aligned", "impulses", "details"):
        if sha256((work / "out/context-net.json").read_bytes()).hexdigest() != CONTEXT:
            raise ValueError("Unexpected regenerated weights")
    if lane in ("wide", "gru", "conv"):
        t.check(work / "cache")
        trainer = "fit" if lane == "wide" else lane
        t.command(sys.executable, f"phase_{trainer}.py", work)
    controls = ["d2", "incumbent"]
    if lane in ("aligned", "impulses", "details"):
        controls.append("n5")
    rows = render(work, "develop", prompts([*controls, *configs]))
    rating(work, "develop", rows, range(0, len(rows), 2))
    result = metrics(rows)
    order = sorted(configs, key=result["ranks"].get)
    print(lane, "order", order, "quality", result["quality"], "rank", result["ranks"])
    return dict(**result, rows=rows, configs=configs, order=order)


def save(work, lane, data):
    data.update(commit=os.environ["GITHUB_SHA"], run=os.environ["GITHUB_RUN_ID"], parents=PARENTS)
    path = work / "out" / (lane + ".json")
    if path.exists():
        raise FileExistsError("The phase report would replace another artifact")
    t.bench.save(path, data)


def pace(work):
    # Repeat each text at two rates. Group by rate so all interventions
    # in one row keep the same sample count and can share the timing check.
    rows = []
    for speed in (1., .90):
        for r in prompts(["v0", "v1", "v2", "v3"])[::2]:
            rows.append(dict(r, index=len(rows), set="pace", speed=speed))
    render(work, "develop", rows)
    rating(work, "develop", rows, range(len(rows)))
    cells = {}
    for start in (0, 12):
        group = rows[start:start+12]
        cells[str(group[0]["speed"])] = dict(scores=t.summarize(group, baseline="v0"), quality=means(group))
    return dict(rows=rows, cells=cells)


def regression(work):
    t.check(work / "cache")
    saved = work / "first/wide.json"
    if sha256(saved.read_bytes()).hexdigest() != "513fdd178804fbd2d463bcd35d1e2a2407cefc946a1612679ab7ea8ef6b3a20e":
        raise ValueError("Mismatched development report")
    data = json.loads(saved.read_bytes())
    # The first hosted report and its model shared a filename. Recreate
    # the seeded fit, and compare its output on each development prompt.
    names = [data["order"][0], min(data["configs"], key=lambda k: data["ranks"][k][1])]
    if names != ["n5", "n0"]:
        raise ValueError("Unexpected development finalists")
    t.command(sys.executable, "phase_fit.py", work)
    dev = prompts(names)
    t.bench.save(work / "develop.json", dev)
    t.parallel(*[(t.command, "node", "phase-render.mjs", work, "develop", str(i)) for i in range(4)])
    differences = []
    for i in range(4):
        for j, generated in t.load(work, f"develop-{i}-audio").items():
            r = data["rows"][int(j)]
            if dev[int(j)]["text"] != r["text"]:
                raise ValueError("Different development sentence")
            for n in names:
                for k in ("peak", "rms"):
                    differences.append(abs(r["audio"][n][k] - generated["metrics"][n][k]))
    if len(differences) != 96:
        raise ValueError("Missing development renders")
    print("Maximum absolute difference on development peak or RMS", max(differences))
    sets = t.previous(work / "cache")
    cases = []
    for rows in sets.values():
        for i, row in enumerate(rows):
            row["names"] = names + (["base"] if i in (0, len(rows)//2, len(rows)-1) else [])
            cases.append(row)
    render(work, "regression", cases)
    net = work / "out/context-net.json"
    return dict(scores={k: t.summarize(group) for k, group in sets.items()}, rows=cases,
                costs={n: lab.cost(cases, n) for n in [*names, "base"]},
                sourceRun=data["run"], finalists=names, maxLevelDifference=max(differences),
                contextSha256=sha256(net.read_bytes()).hexdigest())


def main(work, lane):
    verify(work)
    t.quality96.prefetch(work)
    if lane == "pace":
        data = pace(work)
    elif lane == "regression":
        data = regression(work)
    else:
        data = develop(work, lane)
    save(work, lane, data)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
