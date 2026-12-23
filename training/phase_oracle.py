"""Separate loss in spectral projection from loss when replacing the carrier."""
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys

if __package__:
    from . import lab_quality, teacher, tournament as t
else:
    import lab_quality
    import teacher
    import tournament as t

NAMES = ["teacher", "self", "noise", "pulse"]


def contour(pcm):
    import parselmouth
    pitch = parselmouth.Sound(pcm, sampling_frequency=24000).to_pitch_ac(
        time_step=.005, pitch_floor=75, pitch_ceiling=520)
    times = pitch.xs()
    return dict(start=float(times[0]), step=float(times[1] - times[0]),
                hz=pitch.selected_array["frequency"].tolist())


def retention(reference, measured):
    if (reference["start"] != measured["start"] or reference["step"] != measured["step"]
            or len(reference["hz"]) != len(measured["hz"])):
        raise ValueError("Mismatched Praat grid")
    voiced = kept = correct = 0
    for a, b in zip(reference["hz"], measured["hz"], strict=True):
        if a > 0:
            voiced += 1
            if b > 0:
                kept += 1
                correct += abs(1200 * math.log2(b / a)) <= 100
    if not voiced:
        raise ValueError("No voiced reference frames")
    return dict(referenceVoiced=voiced, retainedVoicing=kept, withinSemitone=correct)


def prepare(work):
    prompts = json.loads(subprocess.check_output(
        ["node", "phase-oracle.mjs", work, "prepare"], cwd=t.HERE))
    if (len(prompts) != 16 or [r["text"] for r in prompts] !=
            [r["text"] for r in t.load(t.HERE, "unseen")]):
        raise ValueError("Expected all sixteen development sentences in order")
    synthesize = teacher.synthesizer(work, 1.0)
    tracks, rows = [], []
    for i, prompt in enumerate(prompts):
        pcm, _ = synthesize(prompt["input"])
        pcm.astype("<f4").tofile(work / f"oracle-{i}-teacher.f32")
        tracks.append(contour(pcm))
        rows.append(dict(index=i, text=prompt["text"], names=NAMES))
    t.bench.save(work / "oracle-f0.json", tracks)
    return rows, tracks


def measure(work, rows, tracks):
    import numpy as np
    predict = lab_quality.predictor(work)
    for i, (row, reference) in enumerate(zip(rows, tracks, strict=True)):
        counts = set()
        for n in NAMES:
            pcm = np.fromfile(work / f"oracle-{i}-{n}.f32", dtype="<f4")
            stats = row["audio"][n]
            stats.update(utmos=predict(lab_quality.wave16(pcm)),
                         rmsDb=10 * math.log10(float(np.mean(pcm.astype(float) ** 2))),
                         peak=float(np.max(np.abs(pcm))),
                         **retention(reference, contour(pcm)))
            counts.add((len(pcm), stats["bands"]))
        if len(counts) != 1:
            raise ValueError("Different durations or band masks")
    result = {}
    for n in NAMES:
        values = [r["audio"][n] for r in rows]
        averages = {k: fmean(v[k] for v in values) for k in ("utmos", "bandMaeDb", "rmsDb")}
        counts = {k: sum(v[k] for v in values)
                  for k in ("referenceVoiced", "retainedVoicing", "withinSemitone")}
        result[n] = dict(**averages, **counts, peak=max(v["peak"] for v in values))
    return result


def main(work):
    import parselmouth
    out = work / "out"
    out.mkdir(exist_ok=True)
    t.quality96.prefetch(work, reference=True)
    rows, tracks = prepare(work)
    t.run(work, "oracle", rows, renderer="phase-oracle.mjs")
    quality = measure(work, rows, tracks)
    scores = t.summarize(rows, baseline="teacher")
    t.bench.save(out / "oracle.json", dict(
        commit=os.getenv("GITHUB_SHA"), corpus="unseen", teacher=teacher.REVISION,
        voice="bf_emma", speed=1, praat=parselmouth.PRAAT_VERSION,
        utmos=lab_quality.DIGEST, projectionPasses=3, bandFloorDb=-80,
        scores=scores, quality=quality, rows=rows))
    print("Oracle quality", quality, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
