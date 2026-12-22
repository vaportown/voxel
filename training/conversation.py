"""Fit duration components and measure the JS planner on separate sentences."""
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from .teacher import RATE, synthesizer
else:
    from teacher import RATE, synthesizer


def intervals(row, durations, audio_end):
    """Index teacher frames by syllable. Split spaces between actual phones."""
    if len(durations) != len(row["input"]) + 2 or any(d <= 0 for d in durations):
        raise ValueError("Teacher duration count or values disagree with input")
    # Kokoro uses 600 samples per frame and an estimated three-frame offset.
    t = max(0, durations[0] - 3)
    times = [t * 600 / RATE]
    for d in durations[1:-1]:
        t += d
        times.append(t * 600 / RATE)
    result = []
    for s in row["segments"]:
        start, a, b, end = s["edges"]
        left, first, last, right = (times[k] for k in (start, a, b, end))
        if start and row["input"][start-1] == " ":
            left = (left + times[start-1]) / 2
        if row["input"][end] == " ":
            right = (right + times[end+1]) / 2
        elif end == len(row["input"]) - 1:
            # Some final phones include the trailing silence. Clip the last
            # phone to the waveform, keeping at least one predicted frame.
            right = min(right, max(audio_end, times[end-1] + 0.025))
        # If a word begins or ends with a vowel, give that vowel its
        # share of the space instead of inventing an onset or coda.
        if start == a:
            first = left
        if b == end:
            last = right
        if not left <= first < last <= right:
            raise ValueError("Invalid syllable alignment")
        result.append([first-left, last-first, right-last])
    return result


def run(work):
    import numpy as np
    work.mkdir(parents=True, exist_ok=True)

    def probe(stage, filename):
        subprocess.run(["node", str(Path(__file__).with_suffix(".mjs")), str(work), stage],
                       check=True)
        return json.loads((work / filename).read_text())

    rows = probe("prepare", "sentences.json")
    phrases = {row["text"][:-1].lower() for row in rows}
    if len(phrases) != len(rows) or {r["split"] for r in rows} != {"train", "test"}:
        raise ValueError("Duplicate, missing, or unknown sentence split")
    synthesize = synthesizer(work, 1.0)
    train = []
    expected = {}
    for i, row in enumerate(rows):
        pcm, frames = synthesize(row["input"])
        # Find the last 10 ms block within 42 dB of peak RMS.
        energy = (pcm[:len(pcm)//240*240].reshape(-1, 240)**2).mean(axis=1)
        end = (1 + int(np.flatnonzero(energy > energy.max()*10**(-4.2))[-1])) / 100
        parts = intervals(row, frames, end)
        if row["split"] == "train":
            for s, target in zip(row["segments"], parts, strict=True):
                train.append((s["features"], target))
        else:
            expected[i] = np.array(parts)
            pcm.astype("<f4").tofile(work / f"{i}-teacher.f32")
        if (i+1) % 10 == 0:
            print(f"Aligned {i+1} sentences")
    keys = sorted({k for x, _ in train for k in x})
    x = np.array([[f.get(k, 0) for k in keys] for f, _ in train])
    y = np.array([t for _, t in train])
    values = np.linalg.solve(x.T @ x + 1.5*np.eye(len(keys)), x.T @ y)
    profile = dict(zip(keys, values.round(6).tolist()))
    (work / "rhythm.json").write_text(json.dumps(profile, allow_nan=False))

    measured = probe("measure", "evaluation.json")
    if [m["index"] for m in measured] != list(expected):
        raise ValueError("Incomplete evaluation")
    report = {"parameters": values.size, "training_syllables": len(train),
              "test_syllables": sum(map(len, expected.values()))}
    for name in ("original", "rhythm"):
        errors = {k: [] for k in ("word", "syllable", "phrase", "onset", "vowel", "coda")}
        for m in measured:
            i = m["index"]
            target = expected[i]
            predicted = np.array(m[name])
            if predicted.shape != target.shape or not np.isfinite(predicted).all():
                raise ValueError("Invalid predictions")
            diff = predicted - target
            for j, part in enumerate(("onset", "vowel", "coda")):
                errors[part].extend(diff[target[:, j] > 0, j])
            errors["syllable"].extend(diff.sum(axis=1))
            starts = [j for j, t in enumerate(rows[i]["tokens"]) if not t.get("continuation")]
            errors["word"].extend(np.add.reduceat(diff.sum(axis=1), starts))
            errors["phrase"].append(diff.sum())
        report[name+"_mae_ms"] = {k: round(float(np.mean(np.abs(v)))*1000, 2)
                                  for k, v in errors.items()}
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    (work / "rhythm-metrics.json").write_text(data)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
