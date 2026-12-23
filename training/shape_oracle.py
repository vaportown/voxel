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


def prepare(work):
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
    return [dict(set="unseen", index=i, text=text, names=NAMES) for i, text in enumerate(texts)]


def differences(rows):
    """Positive rating deltas favor the second cell. Negative WER deltas favor it."""
    results = {}
    words = [len(r["text"].split()) for r in rows]
    for key, (a, b) in PAIRS.items():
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


def main(work):
    import parselmouth
    phase.verify(work)
    out = work / "out"
    if sha256((out / "context-net.json").read_bytes()).hexdigest() != phase.CONTEXT:
        raise ValueError("Mismatched m4 context model")
    t.quality96.prefetch(work, reference=True)
    rows = t.run(work, "cross", prepare(work), renderer="shape-oracle.mjs")
    for part in range(t.bench.PARTS):
        shard = t.load(work, f"cross-{part}-audio")
        for i in range(part, len(rows), t.bench.PARTS):
            rows[i]["alignment"] = shard[str(i)]["alignment"]
    quality = phase.rating(work, "cross", rows, range(len(rows)))
    scores = t.summarize(rows, baseline="m4")
    t.bench.save(out / "cross.json", dict(
        commit=os.getenv("GITHUB_SHA"), run=os.getenv("GITHUB_RUN_ID"), parents=phase.PARENTS,
        context=phase.CONTEXT, teacher=t.teacher.REVISION, voice="bf_emma", speed=1,
        praat=parselmouth.PRAAT_VERSION, utmos=phase.lab_quality.DIGEST,
        rows=rows, quality=quality, scores=scores, changes=differences(rows),
        limits=[
            "The sixteen development sentences have already informed earlier experiments.",
            "The four crossed takes share a teacher voicing mask, a synthetic pulse source, and Voxel timing.",
            "Measured pitch and 40-band teacher power follow the same phone alignment.",
            "Every predicted target includes m4 redistribution at the programmed pitch.",
            "The phone and m4 controls use only predicted inputs. The raw teacher keeps its own timing.",
            "Pitch and spectrum can disagree in a crossed take. UTMOS estimates speech quality.",
        ]))
    print("Crossed rating means", quality, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
