"""Train a small spectral correction and score the shipping JS implementation."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 24000
PITCHES = (55, 62, 69)
BANDS = 20


def check_split(rows):
    for key in ("word", "ipa", "phones"):
        def labels(split):
            return {w[key] for row in rows if row["split"] == split for w in row["words"]}

        train, test = labels("train"), labels("test")
        if not train or not test or train & test:
            raise ValueError(f"Missing or overlapping {key} split")


def spectrum(x, start, end):
    """Three overlapping windows. Discard overall loudness and fine pitch detail."""
    if not 0 <= start < end <= len(x) / RATE:
        raise ValueError("Invalid vowel span")
    samples = []
    for fraction in (.35, .5, .65):
        center = round((start + fraction * (end - start)) * RATE)
        half = min(960, round(.34 * (end - start) * RATE))
        if half < 120:
            raise ValueError("Vowel too short to measure")
        frame = x[center-half:center+half].astype(float)
        power = abs(np.fft.rfft(np.hanning(len(frame)) * frame, n=2400)) ** 2
        samples.append(power[:800])
    power = np.mean(samples, axis=0)
    if not np.isfinite(power).all() or power.max() < 1e-10:
        raise ValueError("Silent or nonfinite vowel")
    # Triangles overlap across one pitch period even in the high register.
    centers = 200 + 400 * np.arange(BANDS)
    bins = np.arange(800) * 10
    weights = np.maximum(0, 1 - np.abs(centers[:, None] - bins) / 550)
    db = 10 * np.log10(weights @ power / weights.sum(axis=1) + power.max() * 1e-7)
    return db - db.mean()


def compare(work, corpus, trained=None):
    cmd = ["node", str(HERE / "probe.mjs"), str(work)]
    if trained:
        cmd.append(str(trained))
    subprocess.run(cmd, check=True)
    times = json.loads((work / "times.json").read_text())
    probes = json.loads((work / "probes.json").read_text())
    pairs = {}
    for probe in probes:
        i, pitch = probe["index"], probe["pitch"]
        reference = np.load(work / f"{i}.npy", allow_pickle=False)
        candidate = np.fromfile(work / probe["file"], dtype="<f4")
        row = corpus[i]
        if len(probe["spans"]) != len(row["words"]):
            raise ValueError("Word count mismatch")
        for j, (ref, sung) in enumerate(zip(times[i], probe["spans"], strict=True)):
            target = spectrum(reference, ref[1], ref[2])
            dry = spectrum(candidate, sung[0], sung[1])
            pairs[i, j, pitch] = (row["split"], sung[2], target - dry)
    return pairs


def fit(pairs, shared=False):
    # Ridge regression shrinks sparse phonetic contexts toward the shared bias.
    train = [(f, y) for split, f, y in pairs.values() if split == "train"]
    keys = ["bias"] if shared else sorted({k for f, _ in train for k in f})
    x = np.array([[f.get(k, 0) for k in keys] for f, _ in train])
    y = np.stack([target for _, target in train])
    weights = np.linalg.solve(x.T @ x + 5 * np.eye(len(keys)), x.T @ y)
    return {"version": 1, "weights": dict(zip(keys, weights.round(5).tolist()))}


def run(work):
    corpus = json.loads((HERE / "corpus.json").read_text())
    check_split(corpus)
    dry = compare(work, corpus)
    trained = work / "envelope.json"
    model = fit(dry)
    encoded = json.dumps(model, separators=(",", ":"), allow_nan=False)
    trained.write_text(encoded)
    shared = work / "shared.json"
    shared.write_text(json.dumps(fit(dry, shared=True), allow_nan=False))
    eq = compare(work, corpus, shared)
    wet = compare(work, corpus, trained)
    expected = {k for k, v in dry.items() if v[0] == "test"}
    if set(wet) != expected or set(eq) != expected:
        raise ValueError("Test rows changed on replay")
    report = {"parameters": len(model["weights"]) * BANDS, "bytes": len(encoded),
              "train_pairs": len(dry) - len(wet), "test_pairs": len(wet)}
    for pitch in (*PITCHES, "all"):
        keys = [k for k in wet if pitch == "all" or k[2] == pitch]
        def distance(rows):
            return np.mean([np.abs(rows[k][2]) for k in keys])
        before, fixed, after = distance(dry), distance(eq), distance(wet)
        report[str(pitch)] = {"dry_mae_db": round(float(before), 4),
                              "fixed_mae_db": round(float(fixed), 4),
                              "wet_mae_db": round(float(after), 4)}
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    (work / "metrics.json").write_text(result + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
