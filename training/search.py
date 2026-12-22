"""Select speech controls with a frozen recognizer on training sentences only."""

import json
import math
from pathlib import Path
from random import Random
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SEED = 24007
BASE = dict(pitch=175, speed=1, expression=1, rhythm=1,
            breath=0.24, effort=0.56, scale=1.045, detail=1, articulation=1)
# Keep the search inside a speech register. Use the studio's slider steps.
RANGES = {
    "pitch": (125, 215, 1), "speed": (0.89, 1.1, 0.01),
    "expression": (0.65, 1.3, 0.01), "rhythm": (0.6, 1, 0.01),
    "breath": (0.06, 0.39, 0.01), "effort": (0.35, 0.85, 0.01),
    "scale": (0.89, 1.14, 0.005), "detail": (0.25, 1, 0.01),
    "articulation": (0.6, 1, 0.01),
}


def settings(values):
    delivery = {"pitch", "speed", "expression", "rhythm"}
    return {"speech": {k: v for k, v in values.items() if k in delivery},
            "voice": {k: v for k, v in values.items() if k not in delivery}}


def candidates():
    """Latin hypercube plus one-axis changes near the baseline."""
    rng = Random(SEED)
    variants = [BASE]
    for key, value in [("pitch", 140), ("pitch", 205), ("speed", 0.91),
                       ("breath", 0.1), ("effort", 0.78), ("scale", 0.94),
                       ("scale", 1.105), ("detail", 0.5)]:
        variants.append({**BASE, key: value})
    grid = [{} for _ in range(96)]
    for key, (lo, hi, step) in RANGES.items():
        strata = list(range(len(grid)))
        rng.shuffle(strata)
        for point, i in zip(grid, strata):
            x = lo + (hi - lo) * (i + 0.5) / len(grid)
            point[key] = round(step * round(x / step), 3)
    return [settings(x) for x in variants + grid]


def split(rows):
    # Split on complete sentences before comparing any controls. Keep a
    # statement and a question in the first, most selective round.
    pool = [row["text"] for row in rows if row["split"] == "train"]
    if len(pool) < 28 or len({s[:-1].lower() for s in pool}) != len(pool):
        raise ValueError("Need at least 28 distinct training sentences")
    Random(SEED).shuffle(pool)
    first = []
    for mark in ".?":
        item = next(s for s in pool if s.endswith(mark))
        pool.remove(item)
        first.append(item)
    return first + pool[:10], pool[10:26]


def evaluate(work, recognize, options, phrases):
    """Keep a single recognizer in memory for every rendering round."""
    with TemporaryDirectory(dir=work) as directory:
        output = subprocess.run(
            ["node", str(HERE / "search.mjs"), directory],
            input=json.dumps(dict(settings=options, phrases=phrases)),
            text=True, stdout=subprocess.PIPE, check=True,
        )
        measurements = json.loads(output.stdout)
        if len(measurements) != len(options) * len(phrases):
            raise ValueError("Incomplete render batch")
        scores = []
        for i, (duration, rms) in enumerate(measurements):
            text = phrases[i % len(phrases)][:-1].lower()
            loss = float(recognize.loss(Path(directory) / f"{i}.f32", text))
            if not math.isfinite(loss):
                raise ValueError("Nonfinite CTC loss")
            scores.append((loss, duration, rms))
        return scores


def regularize(reference, sample, pitch):
    # Penalize large departures from the stock rendering of this sentence.
    # A 15% time shift, 3 dB change, or four semitones each cost ~0.02.
    _, seconds, rms = sample
    return 0.02 * ((math.log(seconds / reference[1]) / 0.14) ** 2
                   + (20 * math.log10(rms / reference[2]) / 3) ** 2
                   + (12 * math.log2(pitch / BASE["pitch"]) / 4) ** 2)


def search(rows, batch):
    fit, validation = split(rows)
    options = candidates()
    active = list(range(len(options)))
    history = {i: [] for i in active}
    metrics = dict(seed=SEED, candidates=len(active), renders=0,
                   fit_sentences=len(fit), validation_sentences=len(validation),
                   rounds=[])

    def score(phrases, results):
        samples = batch([options[i] for i in active], phrases)
        n = len(phrases)
        metrics["renders"] += len(samples)
        for j, i in enumerate(active):
            for k in range(n):
                sample = samples[j*n + k]
                penalty = regularize(samples[k], sample, options[i]["speech"]["pitch"])
                results[i].append((sample[0], penalty))
        ranked = []
        for i in active:
            loss, penalty = map(fmean, zip(*results[i]))
            ranked.append(dict(index=i, ctc=loss, penalty=penalty, objective=loss+penalty))
        return sorted(ranked, key=lambda x: (x["objective"], x["index"]))

    # 105×2 + 16×4 + 6×6 + 3×16 = 358 evaluations. Keep the stock voice
    # first in each batch for paired acoustic comparisons on the same inputs.
    for phrases, keep in [(fit[:2], 15), (fit[2:6], 5), (fit[6:], 2)]:
        ranked = score(phrases, history)
        baseline = next(r for r in ranked if r["index"] == 0)
        metrics["rounds"].append(dict(candidates=len(active), added=len(phrases),
                                      baseline=baseline, best=ranked[0]))
        active = [0] + [r["index"] for r in ranked if r["index"] != 0][:keep]
    # Reset the running scores. Only validation selects between the two
    # finalists and the unchanged voice, which wins exact ties.
    finalists = score(validation, {i: [] for i in active})
    metrics["validation"] = finalists
    metrics["selected"] = finalists[0]["index"]
    return options[metrics["selected"]], metrics


def run(work):
    from recognize import recognizer
    work.mkdir(parents=True, exist_ok=True)
    rows = json.loads((HERE / "conversation.json").read_text())
    recognize = recognizer(work)
    winner, metrics = search(rows, lambda opts, phrases: evaluate(work, recognize, opts, phrases))
    for name, data in [("search-metrics", metrics), ("search", winner)]:
        (work / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
