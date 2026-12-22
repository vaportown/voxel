"""Run from the repository root with python -m training.melody.sweep OUT."""

import json
import sys
from pathlib import Path

import numpy as np

from .features import features, midi, rules

VARIANTS = ("absolute", "interval", "degree", "rhythm", "harmony", "motif", "combined")
WIDTHS = (3, 35, 356, 3570)
SEEDS = (17, 29, 53)
TRAIN_KEYS = (60, 65)
NEW_KEYS = (62, 63, 67)


def load_tunes():
    data = json.loads(Path(__file__).with_name("tunes.json").read_text())
    seen = set()
    for split in ("train", "validation", "test"):
        for tune in data[split]:
            d, b = tune["degrees"], tune["beats"]
            if len(d) < 14 or len(d) != len(b) or not all(0.5 <= x <= 4 for x in b):
                raise ValueError(tune["name"])
            if any(type(x) is not int or not -4 <= x <= 10 for x in d):
                raise ValueError(tune["name"])
            shape = tuple(y - x for x, y in zip(d, d[1:]))
            if max(map(abs, shape)) > 7 or shape in seen:
                raise ValueError(tune["name"])
            seen.add(shape)
    return data


def examples(tune, keys, variant):
    d, b = tune["degrees"], tune["beats"]
    return np.array([features(d[:i], b[:i], key, variant)
                     for key in keys for i in range(3, len(d))], dtype=np.float32)


def forward(x, params):
    w, bias, out, offset = params
    hidden = np.tanh(x @ w + bias)
    return hidden, hidden @ out + offset


def train(x, y, width, seed):
    # Same initialization, full batches and update count for each encoding.
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, 1 / np.sqrt(12), (12, width)).astype("f"),
              np.zeros(width, "f"),
              rng.normal(0, 1 / np.sqrt(width), (width, 15)).astype("f"),
              np.zeros(15, "f")]
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    for step in range(1, 61):
        h, logits = forward(x, params)
        error = np.exp(logits - logits.max(axis=1, keepdims=True))
        error /= error.sum(axis=1, keepdims=True)
        error[np.arange(len(y)), y + 7] -= 1
        error /= len(y)
        dh = (error @ params[2].T) * (1 - h * h)
        gradients = (x.T @ dh, dh.sum(axis=0), h.T @ error, error.sum(axis=0))
        for p, g, m, v in zip(params, gradients, first, second):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            p -= 0.01 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    if not all(np.isfinite(p).all() for p in params):
        raise ValueError("Nonfinite parameters")
    return params


def predict(x, params):
    return forward(x, params)[1].argmax(axis=1) - 7


def metrics(tune, guesses):
    d = tune["degrees"]
    actual = np.diff(d)[2:]
    delta = np.asarray(guesses).reshape(-1, len(actual))
    hits = delta == actual
    errors = [abs(midi(prev + int(step), 60) - midi(target, 60))
              for row in delta for prev, step, target in zip(d[2:], row, d[3:])]
    return dict(exact=float(hits.mean()), changes=float(hits[:, actual != 0].mean()),
                semitones=float(np.mean(errors)), repeats=float((delta == 0).mean()))


def average(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def score(tunes, predictor):
    per_tune = {t["name"]: metrics(t, predictor(t)) for t in tunes}
    return dict(mean=average(list(per_tune.values())), tunes=per_tune)


def rank(row):
    return row["exact"], -row["semitones"]


def rollout(tune, variant, params):
    # The free run stays inside the shared singer and instrument pitch range.
    d = tune["degrees"][:3]
    for _ in range(9):
        x = np.array([features(d, [0.5] * len(d), 62, variant)], "f")
        logits = forward(x, params)[1][0]
        allowed = [i for i in range(15) if 48 <= midi(d[-1] + i - 7, 62) <= 80]
        d.append(d[-1] + max(allowed, key=lambda i: logits[i]) - 7)
    return [midi(n, 62) for n in d]


def export_copy(output, tunes):
    # Project the motif feature onto a legal degree change. For candidate k,
    # 2*k*x - k*k = x*x - (x-k)**2. The maximum is the nearest integer to x.
    # The motif search is upstream and carries the prefix memory.
    k = np.arange(-7, 8, dtype=np.float32)
    path = output / "copy.f32"
    np.stack((14 * k, -k * k)).astype("<f4").tofile(path)
    weights, bias = np.fromfile(path, dtype="<f4").reshape(2, 15)
    checked = 0
    for t in tunes:
        x = examples(t, (62,), "motif")[:, -1:]
        steps = (x * weights + bias).argmax(axis=1) - 7
        d = t["degrees"]
        expected = [rules(d[:i])["copy"] for i in range(3, len(d))]
        np.testing.assert_array_equal(steps, expected)
        checked += len(steps)
    return checked


def sweep(output):
    data = load_tunes()
    output.mkdir(exist_ok=True, parents=True)
    baseline = {}
    for name in rules([0, 1, 2]):
        def guess(t):
            d = t["degrees"]
            return [rules(d[:i])[name] for i in range(3, len(d))]
        baseline[name] = {s: score(data[s], guess) for s in ("validation", "test")}
    rule = max(baseline, key=lambda k: rank(baseline[k]["validation"]["mean"]))
    y = np.concatenate([np.tile(np.diff(t["degrees"])[2:], len(TRAIN_KEYS))
                        for t in data["train"]])
    candidates = []
    for variant in VARIANTS:
        x = np.vstack([examples(t, TRAIN_KEYS, variant) for t in data["train"]])
        validation = [examples(t, NEW_KEYS, variant) for t in data["validation"]]
        for width in WIDTHS:
            models = [train(x, y, width, seed) for seed in SEEDS]
            rows = [metrics(t, [predict(batch, p) for p in models])
                    for t, batch in zip(data["validation"], validation)]
            row = dict(variant=variant, width=width, parameters=sum(p.size for p in models[0]),
                       validation=average(rows))
            candidates.append(row)
            print(variant, row["parameters"], round(row["validation"]["exact"], 4), flush=True)
    # Lock the decision before evaluating matched controls on fresh tunes.
    winner = max(candidates, key=lambda c: (*rank(c["validation"]), -c["parameters"]))
    test = {}
    for variant in VARIANTS:
        x = np.vstack([examples(t, TRAIN_KEYS, variant) for t in data["train"]])
        models = [train(x, y, winner["width"], seed) for seed in SEEDS]
        test[variant] = [score(data["test"], lambda t: predict(examples(t, NEW_KEYS, variant), p))
                         for p in models]
        if variant == winner["variant"]:
            np.savez(output / "selected.npz", **dict(zip(("w", "bias", "out", "offset"), models[0])))
            with np.load(output / "selected.npz", allow_pickle=False) as saved:
                restored = [saved[k] for k in ("w", "bias", "out", "offset")]
            if not np.array_equal(predict(x, restored), predict(x, models[0])):
                raise ValueError("Export changed predictions")
            clips = [rollout(t, variant, restored) for t in data["test"]]
    result = average([r["mean"] for r in test[winner["variant"]]])
    control = baseline[rule]["test"]["mean"]
    passed = (result["exact"] > control["exact"] and result["changes"] > control["changes"]
              and result["semitones"] <= control["semitones"])
    summary = dict(winner=winner, test=result, rule=rule, control=control, beatsRule=passed,
                   fixedSize=[c for c in candidates if c["width"] == winner["width"]])
    summary["matchedTest"] = {k: average([r["mean"] for r in v]) for k, v in test.items()}
    summary["repeatedRollouts"] = sum(len(set(notes[3:])) == 1 for notes in clips)
    summary["copyPrefixes"] = export_copy(output, sum(data.values(), []))
    print(json.dumps(summary))
    report = dict(summary=summary, seeds=SEEDS, validation=candidates, models=test,
                  baselines=baseline, freeRuns=clips, exportSeed=SEEDS[0])
    (output / "sweep.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    sweep(Path(sys.argv[1]))
