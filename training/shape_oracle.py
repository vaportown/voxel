"""Cross teacher and predicted targets with two F0 tracks on the Voxel clock."""
from hashlib import sha256
import os
from pathlib import Path
from statistics import fmean
import sys

if __package__:
    from . import experiment, phase, phase_oracle, tournament as t
else:
    import experiment
    import phase
    import phase_oracle
    import tournament as t

NAMES = ["m4", "phone", "predictedProgrammed", "predictedMeasured",
         "teacherProgrammed", "teacherMeasured", "teacher"]
PAIRS = {
    "carrier": ("m4", "phone"),
    "voicing": ("phone", "predictedProgrammed"),
    "pitchOnPrediction": ("predictedProgrammed", "predictedMeasured"),
    "pitchOnTeacher": ("teacherProgrammed", "teacherMeasured"),
    "spectrumOnProgrammed": ("predictedProgrammed", "teacherProgrammed"),
    "spectrumOnMeasured": ("predictedMeasured", "teacherMeasured"),
}
ENVELOPE = ["m4", "level", "broad", "broadLevel", "fullShape", "full", "teacher"]
MASK = ["m4", "phoneNoise", "partialNoise", "measuredNoise", "consonantNoise", "teacher"]
NOISE = {key: ("m4", key) for key in MASK[1:-1]}
NOISE["measuredVsPlanned"] = ("phoneNoise", "measuredNoise")
SWAPS = {
    "levelOnPrediction": ("m4", "level"),
    "levelOnBroad": ("broad", "broadLevel"),
    "levelOnFull": ("fullShape", "full"),
    "broadOnPrediction": ("m4", "broad"),
    "broadOnTeacher": ("level", "broadLevel"),
    "fineOnPrediction": ("broad", "fullShape"),
    "fineOnTeacher": ("broadLevel", "full"),
    "broadAndLevel": ("m4", "broadLevel"),
    "fullAndLevel": ("m4", "full"),
}


def prepare(work, names=NAMES):
    import numpy as np
    t.command("node", "shape-oracle.mjs", work, "prepare")
    prompts = t.load(work, "manifest")
    texts = [row["text"] for row in t.load(t.HERE, "unseen")]
    if len(set(texts)) != 16 or [row["text"] for row in prompts] != texts:
        raise ValueError("Expected the sixteen retired speech prompts")
    experiment.labels(work, 0, parts=1, tokens=True)
    tracks = [phase_oracle.contour(np.fromfile(work / f"{i}-teacher.f32", dtype="<f4"))
              for i in range(len(texts))]
    t.bench.save(work / "cross-f0.json", tracks)
    return [dict(set="unseen", index=i, text=text, names=names) for i, text in enumerate(texts)]


def differences(rows, pairs=PAIRS):
    """Positive rating deltas favor the second cell. Negative WER deltas favor it."""
    results = {}
    words = [len(r["text"].split()) for r in rows]
    for key, (a, b) in pairs.items():
        delta = [r["quality"][b]["utmos"] - r["quality"][a]["utmos"] for r in rows]
        change = dict(first=a, second=b, utmosDelta=fmean(delta),
                      higher=sum(d > 0 for d in delta), lower=sum(d < 0 for d in delta))
        for engine in t.bench.ENGINES:
            edits = []
            for row in rows:
                ref = row["text"][:-1].lower().split()
                costs = [t.bench.recognize.distance(ref, row["heard"][n][engine].split())
                         for n in (a, b)]
                edits.append(costs[1] - costs[0])
            change[engine] = t.bench.paired(words, edits)
        results[key] = change
    return results


def main(work, stage="cross"):
    import parselmouth
    panels = {"cross": (NAMES, PAIRS), "envelope": (ENVELOPE, SWAPS), "mask": (MASK, NOISE)}
    if stage not in panels:
        raise ValueError("Unknown diagnostic panel")
    names, pairs = panels[stage]
    phase.verify(work)
    out = work / "out"
    if sha256((out / "context-net.json").read_bytes()).hexdigest() != phase.CONTEXT:
        raise ValueError("Mismatched m4 context model")
    t.quality96.prefetch(work, reference=True)
    rows = t.run(work, stage, prepare(work, names),
                 renderer="shape-oracle.mjs")
    for part in range(t.bench.PARTS):
        shard = t.load(work, f"{stage}-{part}-audio")
        for i in range(part, len(rows), t.bench.PARTS):
            rows[i]["alignment"] = shard[str(i)]["alignment"]
    quality = phase.rating(work, stage, rows, range(len(rows)))
    scores = t.summarize(rows, baseline="m4")
    t.bench.save(out / f"{stage}.json", dict(
        commit=os.getenv("GITHUB_SHA"), run=os.getenv("GITHUB_RUN_ID"), parents=phase.PARENTS,
        context=phase.CONTEXT, teacher=t.teacher.REVISION, voice="bf_emma", speed=1,
        praat=parselmouth.PRAAT_VERSION, utmos=phase.lab_quality.DIGEST,
        rows=rows, quality=quality, scores=scores, changes=differences(rows, pairs),
        limits=[
            "The sixteen development sentences have already informed earlier experiments.",
            "All six Voxel takes share the m4 physical carrier, programmed pitch, and timing.",
            "The teacher recording keeps its own timing. Praat tracks are diagnostic only.",
            "Level, broadLevel, and full use aligned teacher frame power. The others use m4 power.",
            "Broad transfers a smoothed power ratio before pitch redistribution.",
            "Full and fullShape retain teacher harmonic detail, which can conflict with Voxel pitch.",
            "Frame power is matched at the target. Projection can change output levels.",
            "Only m4 uses predicted inputs alone. UTMOS estimates speech quality.",
        ] if stage == "envelope" else [
            "The sixteen sentences are development prompts. UTMOS estimates speech quality.",
            "The m4 spectral targets stay fixed while a noise source replaces parts of the carrier.",
            "PhoneNoise uses planned voicing. The other three substitutions require teacher audio.",
            "The pitch tracker can mistake weak, periodic sounds for noise.",
            "Kokoro retains its own timing. The Voxel variants share a timeline.",
        ] if stage == "mask" else [
            "The sixteen development sentences have already informed earlier experiments.",
            "The four crossed takes share a teacher voicing mask, a synthetic pulse source, and Voxel timing.",
            "Measured pitch and 40-band teacher power follow the same phone alignment.",
            "Every predicted target includes m4 redistribution at the programmed pitch.",
            "The phone and m4 controls use only predicted inputs. The raw teacher keeps its own timing.",
            "Pitch and spectrum can disagree in a crossed take. UTMOS estimates speech quality.",
        ]))
    print("Crossed rating means", quality, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), *sys.argv[2:])
