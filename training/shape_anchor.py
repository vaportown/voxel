"""Compare pitch trackers and isolated fundamental reinforcement on the melody grid."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

if __package__:
    from . import shape_song as melody, phase_song as phase, tournament as t, rescore
else:
    import shape_song as melody
    import phase_song as phase
    import tournament as t
    import rescore

NAMES = (phase.BASE, "upper", "harmonic", "light", "strong")
# Text, score and upper transcripts from the preceding melody report.
UPPER = "4c11e06a41b356d0159896e29b181752f728b35a590d983c54f8bb63b4905c4d"


def digest(rows):
    items = [[r["text"], r["pitch"], r["ms"], r["heard"]["upper"]] for r in rows]
    return sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def local(samples, times, oscillator):
    """Estimate each 40 ms frame independently, without a pitch prior or path smoothing."""
    import numpy as np
    start = np.rint(np.asarray(times)*24000).astype(int) - 480
    frames = samples[start[:, None] + np.arange(960)].astype(float)
    frames -= frames.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(frames, n=2048))**2, axis=1)[:, :513]
    energy = np.pad((frames**2).cumsum(axis=1), ((0, 0), (1, 0)))
    lag = np.arange(ac.shape[1])
    ac *= 2 / np.maximum(1e-12, energy[:, 960-lag] + energy[:, -1:] - energy[:, lag])
    # Rank parabolically interpolated peaks, favoring the shorter period
    # when two correlations differ by less than 0.01 per octave.
    a, b, c = ac[:, :-2], ac[:, 1:-1], ac[:, 2:]
    peak = (b > a) & (b >= c)
    shift = np.where(peak, .5 * (c-a) / np.maximum(1e-12, 2*b-a-c), 0.)
    period = lag[1:-1] + shift
    height = b + .25 * shift * (c-a)
    valid = peak & (period >= 20) & (period <= 320) & (height >= .62)
    rank = np.where(valid, height - .01*np.log2(period), -np.inf)
    hz = 24000 / period[np.arange(len(frames)), rank.argmax(axis=1)]
    hz[~valid.any(axis=1)] = 0
    # Only these diagnostic lags use the oscillator, never the estimate above.
    return dict(hz=hz.tolist(), similarity=[
        np.interp(24000 / f * np.arange(1, 4), lag, row).tolist()
        for f, row in zip(oscillator, ac, strict=True)])


def diagnostics(rows, name):
    import numpy as np
    def join(field):
        return np.concatenate([r[field][name] for r in rows])
    target = np.concatenate([r["targets"] for r in rows])
    hz = np.concatenate([r["local"][name]["hz"] for r in rows])
    corr = np.concatenate([r["local"][name]["similarity"] for r in rows])
    half = abs(1200*np.log2(np.maximum(1, join("tracks"))*2/target)) <= 100
    correct = abs(1200*np.log2(np.maximum(1, hz)/target)) <= 100
    def summary(mask):
        return dict(frames=int(mask.sum()), localWithinSemitone=int(correct[mask].sum()),
                    medianSimilarity=np.median(corr[mask], axis=0).tolist() if mask.any() else None,
                    medianOddHalfDb=float(np.median(join("oddHalfDb")[mask])) if mask.any() else None)
    return dict(local=phase.lab_pitch.summarize(hz, target), all=summary(target > 0),
                praatHalf=summary(half))


def main(work):
    import numpy as np
    import parselmouth
    out = work / "out"
    out.mkdir(exist_ok=True)
    rows = melody.prompts()
    for r in rows:
        r.update(set="anchor", names=NAMES)
    t.quality96.prefetch(work)
    t.run(work, "anchor", rows, renderer="shape-anchor.mjs")
    phase.measure(work, "anchor", rows, NAMES)
    for i, row in enumerate(rows):
        row["local"] = {n: local(np.fromfile(work / f"anchor-{i}-{n}.f32", dtype="<f4"),
                                 row["times"], row["oscillator"]) for n in NAMES}
    result = phase.summary(rows, NAMES)
    result["vsUpper"] = {n: {e: rescore.compare(rows, n, "upper", e) for e in t.bench.ENGINES}
                         for n in NAMES[2:]}
    for block, group in [(result["stats"], rows)] + [
            (result["byPitch"][str(p)], [r for r in rows if r["pitch"] == p]) for p in (53, 65)]:
        melody.directional(block, group)
        for n in NAMES:
            block[n]["diagnostics"] = diagnostics(group, n)
    actual = digest(rows)
    result.update(upperCheck=dict(expected=UPPER, actual=actual, matches=actual == UPPER),
                  commit=os.getenv("GITHUB_SHA"), praat=parselmouth.PRAAT_VERSION, rows=rows)
    t.bench.save(out / "anchor.json", result)
    print("Upper transcript check", result["upperCheck"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
