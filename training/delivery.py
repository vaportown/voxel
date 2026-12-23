"""Fit the speech planner and compare it with Voxel and native Kokoro."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import evaluate, pack_comparison, pitch, recognize, teacher, whisper_check
else:
    import evaluate, pack_comparison, pitch, recognize, teacher, whisper_check

HERE = Path(__file__).resolve().parent
ENGINES = {"ctc": recognize.recognizer, "whisper": whisper_check.recognizer}
MIXES = {
    "pitch": dict(pitchMix=1, timingMix=0),
    "half": dict(pitchMix=0.5, timingMix=0.5),
    "full": dict(pitchMix=1, timingMix=1),
    "timing": dict(pitchMix=0, timingMix=1),
}


def load(path):
    return json.loads(path.read_text())


def save(work, name, obj):
    (work / (name + ".json")).write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


def design(x, spans, times):
    """Match the two smoothstep curves and shared edge knots in the source."""
    import numpy as np
    n, d = x.shape
    # Output weights are grouped by knot: start, centre, end.
    basis = np.zeros((n, 3, 3*d))
    for k in range(3):
        basis[:, k, k*d:(k+1)*d] = x
    shared = (basis[:-1, 2] + basis[1:, 0]) * 0.5
    basis[:-1, 2] = basis[1:, 0] = shared
    i = np.searchsorted(spans[:, 3], times).clip(0, n-1)
    u = (2*(times - spans[i, 0]) / (spans[i, 3] - spans[i, 0])).clip(0, 2)
    k = (u >= 1).astype(int)
    t = u - k
    s = (t*t*(3 - 2*t))[:, None]
    return (1 - s) * basis[i, k] + s * basis[i, k+1]


def ridge(x, y, decay):
    import numpy as np
    return np.linalg.solve(x.T @ x + decay*np.eye(x.shape[1]), x.T @ y)


def fit(work):
    import numpy as np
    rows = load(work / "manifest.json")
    if len(rows) != 240 or any(r["split"] != "train" for r in rows):
        raise ValueError("Only the 240 training sentences can supply targets")
    keys = sorted({key for r in rows for x in r["features"] for key in x})
    timing, length, melody, offsets = [], [], [], []
    for i, row in enumerate(rows):
        x = np.array([[f.get(key, 0) for key in keys] for f in row["features"]])
        spans = np.array(load(work / f"{i}-alignment.json"))
        if spans.shape != (len(x), 4) or not np.all(spans[:, 2] > spans[:, 1]):
            raise ValueError("Invalid training alignment")
        timing.append(x)
        length.append(np.diff(spans, axis=1))
        times, hz = pitch.track(np.fromfile(work / f"{i}-teacher.f32", dtype="<f4"))
        keep = ((times >= spans[0, 0]) & (times < spans[-1, 3])
                & (hz > 95) & (hz < 390))
        if keep.sum() < 3:
            continue
        notes = 12 * np.log2(hz[keep])
        # Remove the teacher's register and limit the influence of octave errors.
        offsets.append((notes - np.median(notes)).clip(-8, 8))
        melody.append(design(x, spans, times[keep]))
    if len(melody) < 220:
        raise ValueError("Insufficient voiced training data")
    x, y = np.vstack(melody), np.concatenate(offsets)
    w = ridge(x, y, 28)
    # Downweight isolated pitch errors after the first fit.
    scale = np.sqrt(2.5 / np.maximum(2.5, np.abs(x @ w - y)))
    w = ridge(x * scale[:, None], y * scale, 28).reshape(3, -1).T
    t = np.vstack(timing)
    durations = ridge(t, np.vstack(length), 2)
    weights = {name: dict(zip(keys, values.round(6).tolist()))
               for name, values in [("pitch", w), ("timing", durations)]}
    save(work, "fit", weights)
    stats = dict(training_sentences=len(rows), voiced_sentences=len(melody),
                 syllables=len(t), voiced_frames=len(y), coefficients=w.size + durations.size)
    print(stats, flush=True)
    return weights, stats


def transcribe(work, rows, split, variants, engine):
    transcriber = ENGINES[engine](work)
    metrics = {}
    for name in ["kokoro", *variants]:
        group = [(r["text"], work / (f"reference-{i}.f32" if name == "kokoro"
                                      else f"take-{i}-{name}.f32"))
                 for i, r in enumerate(rows) if r["split"] == split]
        metrics[name] = evaluate.score(transcriber, group)
        print(engine, split, name, metrics[name], flush=True)
    save(work, f"{split}-{engine}", metrics)


def select(scores):
    # Rank on validation only. Retain the previous voice as a separate control.
    def rank(name):
        return tuple(sum(scores[e][name][metric] for e in ENGINES)
                     for metric in ("word_edits", "character_edits"))
    return min(MIXES, key=rank)


def run(work, rows):
    from prosody_score import acoustic
    work.mkdir(parents=True, exist_ok=True)

    def command(*args):
        subprocess.run(args, check=True, cwd=HERE)

    def parallel(jobs):
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(command, sys.executable, *args) for args in jobs]
            for f in futures:
                f.result()

    def compare(split, variants):
        save(work, "variants", variants)
        command("node", "delivery.mjs", work, split)
        parallel([("delivery.py", work, split, e) for e in ENGINES])
        return {e: load(work / f"{split}-{e}.json") for e in ENGINES}

    command("node", "delivery.mjs", work, "prepare")
    for name in teacher.PINS:
        teacher.asset(work / "kokoro", name)
    parallel([("reference.py", work), ("experiment.py", work, "0"), ("experiment.py", work, "1")])
    if [r["text"] for r in load(work / "reference.json")] != [r["text"] for r in rows]:
        raise ValueError("Missing or reordered Kokoro reference")
    weights, stats = fit(work)
    validation = compare("validation", {"baseline": {}, **MIXES})
    choice = select(validation)
    print("Selected", choice, flush=True)
    save(work, "delivery", {**weights, **MIXES[choice]})
    variants = {"baseline": {}, "delivery": MIXES[choice]}
    test = compare("test", variants)
    result = dict(fit=stats, validation=validation, selected=choice, test=test,
                  acoustic=acoustic(work, rows, list(variants)))
    save(work, "delivery-metrics", result)
    pack_comparison.pack(work, rows, "delivery")


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    work = Path(sys.argv[1]).resolve()
    rows = load(HERE / "challenge.json")
    if len(sys.argv) == 2:
        run(work, rows)
    elif len(sys.argv) == 4 and sys.argv[2] in ("validation", "test") and sys.argv[3] in ENGINES:
        transcribe(work, rows, sys.argv[2], load(work / "variants.json"), sys.argv[3])
    else:
        sys.exit("Expected a work directory")
