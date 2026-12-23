"""Choose a register-sensitive correction before rendering the held-out lyrics."""
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import lab_energy, lab_pitch, rescore, tournament as t
else:
    import lab_energy
    import lab_pitch
    import rescore
    import tournament as t

BASE = "speechCore"
CANDIDATES = ("upper", "narrow")


def prompts(split, names):
    rows = json.loads(subprocess.check_output(
        ["node", "phase-song.mjs", "grid", split], cwd=t.HERE))
    lyrics = [r["text"] for r in rows[:12]]
    expected = [(text, pitch, ms) for pitch in (53, 65) for ms in (270, 560) for text in lyrics]
    if (len(set(lyrics)) != 12 or [r["index"] for r in rows] != list(range(48))
            or [(r["text"], r["pitch"], r["ms"]) for r in rows] != expected):
        raise ValueError("Expected twelve lyrics at both pitches and durations")
    for row in rows:
        row.update(set=split, names=names)
    return rows


def third_energy(pcm, centers, hz):
    """Compare weak third partials to the same six harmonics as oddHalfDb."""
    import numpy as np
    window = np.hanning(961)[:-1]
    size = 8 * len(window)
    result = []
    for first in range(0, len(hz), 64):
        f = hz[first:first+64, None]
        start = np.rint(centers[first:first+64] * 24000).astype(int) - 480
        frames = pcm[start[:, None] + np.arange(960)]
        power = np.abs(np.fft.rfft(frames * window, n=size) * (2 / window.sum())) ** 2
        bins = f * np.arange(1, 19) / 3 * size / 24000
        lo = bins.astype(int)
        j = np.arange(len(f))[:, None]
        peaks = power[j, lo] * (1 - (bins - lo)) + power[j, lo + 1] * (bins - lo)
        # Mean of the two offsets per harmonic keeps the noise floor comparable.
        thirds = (peaks[:, ::3].sum(1) + peaks[:, 1::3].sum(1)) / 2
        ratio = np.maximum(1e-12, thirds) / np.maximum(1e-12, peaks[:, 2::3].sum(1))
        result.extend((10 * np.log10(ratio)).tolist())
    return result


def measure(work, split, rows, names):
    import numpy as np
    for part in range(t.bench.PARTS):
        info = t.load(work, f"{split}-{part}-audio")
        for i in range(part, len(rows), t.bench.PARTS):
            row = rows[i]
            windows = info[str(i)]["windows"]
            centers, targets, oscillator = (np.array([w[k] for w in windows])
                                           for k in ("time", "target", "hz"))
            row.update(times=centers.tolist(), targets=targets.tolist(),
                       oscillator=oscillator.tolist(), tracks={}, oddHalfDb={})
            if "thirds" in names:
                row["thirdDb"] = {}
            for name in names:
                pcm = np.fromfile(work / f"{split}-{i}-{name}.f32", dtype="<f4")
                row["tracks"][name] = lab_pitch.track(pcm, centers).tolist()
                row["oddHalfDb"][name] = lab_energy.energy(pcm, centers, oscillator)["oddHalfDb"]
                if "thirds" in names:
                    row["thirdDb"][name] = third_energy(pcm, centers, oscillator)
                    row["audio"][name].update(peak=float(np.max(np.abs(pcm))),
                                              rail=int(np.sum(np.abs(pcm) >= .999)), samples=len(pcm))


def statistics(rows, names):
    import numpy as np
    target = np.concatenate([r["targets"] for r in rows])
    tracks = {n: np.concatenate([r["tracks"][n] for r in rows]) for n in names}
    active = np.all(np.stack(list(tracks.values())) > 0, axis=0)
    if not active.any() or not all(np.isfinite(track).all() for track in tracks.values()):
        raise ValueError("Missing matched pitch observations")
    stats = {}
    for n, hz in tracks.items():
        ratios = np.concatenate([r["oddHalfDb"][n] for r in rows])
        stats[n] = dict(**lab_pitch.summarize(hz, target),
                        matched=lab_pitch.summarize(hz[active], target[active]),
                        medianOddHalfDb=float(np.median(ratios)),
                        maxSustainDeltaDb=max(abs(r["audio"][n]["sustainDb"] -
                                                  r["audio"][BASE]["sustainDb"]) for r in rows))
        if "thirds" in names:
            cents = 1200 * np.log2(target[hz > 0] / hz[hz > 0])
            stats[n].update(half=int(np.sum(abs(cents - 1200) <= 100)),
                            third=int(np.sum(abs(cents - 1200 * np.log2(3)) <= 100)),
                            medianThirdDb=float(np.median(np.concatenate([r["thirdDb"][n] for r in rows]))),
                            peak=max(r["audio"][n]["peak"] for r in rows),
                            rail=sum(r["audio"][n]["rail"] for r in rows),
                            samples=sum(r["audio"][n]["samples"] for r in rows))
    return stats


def select(scores, stats):
    # A two-point reduction in failed windows offsets one percentage point
    # of mean WER. Missing estimates cost the same as large pitch errors.
    costs = {}
    for n in CANDIDATES:
        p = stats[n]
        if not 0 <= p["gross"] <= p["voiced"] <= p["frames"] or not p["frames"]:
            raise ValueError("Invalid pitch counts")
        failed = p["gross"] + p["frames"] - p["voiced"]
        wer = sum(scores[n][e]["word_edits"] / scores[n][e]["words"] for e in t.bench.ENGINES) / 2
        costs[n] = dict(meanWer=wer, failed=failed, loss=wer + .5 * failed / p["frames"])
    return dict(winner=min(costs, key=lambda n: costs[n]["loss"]), costs=costs,
                pitchWeight=.5, tieOrder=CANDIDATES)


def evaluate(work, split, names, previous=()):
    rows = prompts(split, names)
    if set(r["text"] for r in rows).intersection(r["text"] for r in previous):
        raise ValueError("Repeated development lyric")
    t.run(work, split, rows, renderer="phase-song.mjs")
    measure(work, split, rows, names)
    return dict(**summary(rows, names), rows=rows)


def summary(rows, names):
    scores = t.summarize(rows, baseline=BASE)
    for engines in scores.values():
        for metrics in engines.values():
            metrics.pop("paired", None)  # Use lyric-level draws for all intervals.
    paired = {n: {e: rescore.compare(rows, n, BASE, e) for e in t.bench.ENGINES}
              for n in names if n != BASE}
    by_pitch = {str(p): statistics([r for r in rows if r["pitch"] == p], names) for p in (53, 65)}
    stats = statistics(rows, names)
    result = dict(scores=scores, paired=paired, stats=stats, byPitch=by_pitch)
    if "thirds" in names:
        result["vsUpper"] = {e: rescore.compare(rows, "thirds", "upper", e) for e in t.bench.ENGINES}
        result["costs"] = {}
        for n in names:
            p = stats[n]
            failed = p["frames"] - p["voiced"] + p["gross"]
            wer = sum(m["word_edits"] / m["words"] for m in scores[n].values()) / 2
            result["costs"][n] = dict(meanWer=wer, failed=failed, loss=wer + .5 * failed / p["frames"])
    return result


def followup(work):
    # Both earlier grids informed this fixed design. The third grid is new.
    names = [BASE, "upper", "thirds"]
    first = evaluate(work, "develop", names)
    second = evaluate(work, "test", names, first["rows"])
    prior = first.pop("rows") + second.pop("rows")
    development = dict(**summary(prior, names), grids=[first, second], rows=prior)
    test = evaluate(work, "thirds", names, prior)
    return dict(correction="thirds", development=development, test=test,
                combined=summary(prior + test["rows"], names))


def main(work, thirds=False):
    import parselmouth
    out = work / "out"
    out.mkdir(exist_ok=True)
    t.quality96.prefetch(work)
    if thirds:
        t.bench.save(out / "thirds.json", dict(commit=os.getenv("GITHUB_SHA"),
                     praat=parselmouth.PRAAT_VERSION, **followup(work)))
        return
    development = evaluate(work, "develop", [BASE, *CANDIDATES])
    selection = select(development["scores"], development["stats"])
    t.bench.save(work / "song-lock.json", selection)
    print("Locked singing correction", selection, flush=True)
    test = evaluate(work, "test", [BASE, "song", selection["winner"]], development["rows"])
    t.bench.save(out / "singing.json", dict(commit=os.getenv("GITHUB_SHA"),
                 praat=parselmouth.PRAAT_VERSION, selection=selection,
                 development=development, test=test))


if __name__ == "__main__":
    if sys.argv[2:] not in ([], ["thirds"]):
        raise ValueError("Expected WORK and optional thirds")
    main(Path(sys.argv[1]).resolve(), bool(sys.argv[2:]))
