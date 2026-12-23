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
            for name in names:
                pcm = np.fromfile(work / f"{split}-{i}-{name}.f32", dtype="<f4")
                row["tracks"][name] = lab_pitch.track(pcm, centers).tolist()
                row["oddHalfDb"][name] = lab_energy.energy(pcm, centers, oscillator)["oddHalfDb"]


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
    scores = t.summarize(rows, baseline=BASE)
    for engines in scores.values():
        for metrics in engines.values():
            metrics.pop("paired", None)  # Use lyric-level draws for all intervals.
    paired = {n: {e: rescore.compare(rows, n, BASE, e) for e in t.bench.ENGINES}
              for n in names if n != BASE}
    by_pitch = {str(p): statistics([r for r in rows if r["pitch"] == p], names) for p in (53, 65)}
    return dict(scores=scores, paired=paired, stats=statistics(rows, names),
                byPitch=by_pitch, rows=rows)


def main(work):
    import parselmouth
    out = work / "out"
    out.mkdir(exist_ok=True)
    t.quality96.prefetch(work)
    development = evaluate(work, "develop", [BASE, *CANDIDATES])
    selection = select(development["scores"], development["stats"])
    t.bench.save(work / "song-lock.json", selection)
    print("Locked singing correction", selection, flush=True)
    test = evaluate(work, "test", [BASE, "song", selection["winner"]], development["rows"])
    t.bench.save(out / "singing.json", dict(commit=os.getenv("GITHUB_SHA"),
                 praat=parselmouth.PRAAT_VERSION, selection=selection,
                 development=development, test=test))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
