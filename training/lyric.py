"""Measure fractional harmonic removal on new lyrics at two pitches and durations."""
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

if __package__:
    from . import phase_song as phase, rescore, shape_anchor, shape_song, tournament as t
else:
    import phase_song as phase
    import rescore
    import shape_anchor
    import shape_song
    import tournament as t

PITCHES = (53, 65)
DURATIONS = (300, 500)
NAMES = (phase.BASE, "upper", "thirdNotch", "lowNotch", "wideNotch")
RANGE = (phase.BASE, "upper", "lowNotch", "fullDepth")


def prompts(split="lyric"):
    panel = json.loads(subprocess.check_output(["node", "lyric.mjs", "grid", split], cwd=t.HERE))
    filters = panel["filters"]
    names = (*NAMES[:2], *filters)
    rows = panel["rows"]
    lyrics = [r["text"] for r in rows[:12]]
    expected = [(text, p, d) for p in PITCHES for d in DURATIONS for text in lyrics]
    panels = {"lyric": NAMES, "lyric-confirm": (*NAMES[:2], "lowNotch"),
              "lyric-bass": (*NAMES[:2], "lowNotch", "halfDepth", "fullDepth"),
              "lyric-range": RANGE, "lyric-landing": RANGE}
    if (names != panels[split] or len(set(lyrics)) != 12
            or [r["index"] for r in rows] != list(range(48))
            or [(r["text"], r["pitch"], r["ms"]) for r in rows] != expected):
        raise ValueError("Expected the locked filters and twelve lyrics at both pitches and durations")
    for row in rows:
        row.update(set=split, names=names)
    return rows, filters


def measure(work, rows, split, names):
    import numpy as np
    phase.measure(work, split, rows, names)
    for i, row in enumerate(rows):
        centers, oscillator = np.asarray(row["times"]), np.asarray(row["oscillator"])
        row.update(local={}, thirdDb={})
        for name in names:
            signal = np.fromfile(work / f"{split}-{i}-{name}.f32", dtype="<f4")
            row["local"][name] = shape_anchor.local(signal, centers, oscillator)
            row["thirdDb"][name] = phase.third_energy(signal, centers, oscillator)
            row["audio"][name].update(peak=float(np.max(np.abs(signal))),
                                      rail=int(np.sum(np.abs(signal) >= .999)), samples=len(signal))


def diagnostics(stats, rows):
    shape_song.directional(stats, rows)
    for name, counts in stats.items():
        audio = [r["audio"][name] for r in rows]
        counts.update(medianThirdDb=median(x for r in rows for x in r["thirdDb"][name]),
                      diagnostics=shape_anchor.diagnostics(rows, name),
                      peak=max(a["peak"] for a in audio), rail=sum(a["rail"] for a in audio),
                      samples=sum(a["samples"] for a in audio))
        # Losing a previously voiced window cannot count as a pitch improvement.
        for pitch in (counts, counts["diagnostics"]["local"]):
            pitch["failed"] = pitch["gross"] + pitch["frames"] - pitch["voiced"]
    return stats


def pitch_comparison(rows, name, *, local=False, baseline="upper"):
    """Resample whole lyrics. Overlapping windows and repeats share a draw."""
    groups = {}
    for row in rows:
        totals = groups.setdefault(row["text"], [0, 0])
        totals[0] += len(row["targets"])
        for n, direction in ((baseline, -1), (name, 1)):
            hz = row["local"][n]["hz"] if local else row["tracks"][n]
            for value, target in zip(hz, row["targets"], strict=True):
                if not math.isfinite(value) or value < 0 or not 0 < target < math.inf:
                    raise ValueError("Invalid lyric frequency")
                if value == 0 or abs(1200 * math.log2(value / target)) > 600:
                    totals[1] += direction
    counts, changes = zip(*groups.values())
    if len(groups) != 12 or not all(counts):
        raise ValueError("Expected twelve lyrics with sustained pitch")
    result = t.bench.paired(counts, list(changes))
    return dict(groups=len(groups), fewer=result["better"], more=result["worse"],
                tied=result["tied"], failedDelta=sum(changes),
                delta=result["wer_delta"], ci95=result["wer_delta_ci95"])


def versus_low_notch(rows, name):
    return dict(praat=pitch_comparison(rows, name, baseline="lowNotch"),
                local=pitch_comparison(rows, name, local=True, baseline="lowNotch"),
                **{e: rescore.compare(rows, name, "lowNotch", e) for e in t.bench.ENGINES})


def transfer(rows):
    """Pair sustained levels on the shared 40 ms windows of each performance."""
    differences = []
    frames = 0
    for row in rows:
        base, trial = (row["audio"][n] for n in RANGE[2:])
        count = len(row["targets"])
        delta = trial["sustainDb"] - base["sustainDb"]
        if (base["samples"] != trial["samples"] or not math.isfinite(delta)
                or not count or base["frames"] != count or trial["frames"] != count):
            raise ValueError("Expected matched sustained windows for both depths")
        differences.append(abs(delta))
        frames += count
    return dict(**versus_low_notch(rows, "fullDepth"), matchedPower=dict(
        performances=len(rows), frames=frames, medianAbsDeltaDb=median(differences),
        maxAbsDeltaDb=max(differences)))


def summary(rows, names=NAMES):
    result = phase.summary(rows, names)
    result["vsUpper"] = {n: {e: rescore.compare(rows, n, "upper", e) for e in t.bench.ENGINES}
                         for n in names[2:]}
    result["pitchVsUpper"] = {n: dict(praat=pitch_comparison(rows, n),
                                    local=pitch_comparison(rows, n, local=True)) for n in names[2:]}
    if names == RANGE:
        result["vsLowNotch"] = {"fullDepth": transfer(rows)}
        result["byPitchVsLowNotch"] = {}
    elif "fullDepth" in names:
        result["vsLowNotch"] = {n: versus_low_notch(rows, n) for n in names[3:]}
    diagnostics(result["stats"], rows)
    result["byScore"] = {}
    for p in PITCHES:
        register = [r for r in rows if r["pitch"] == p]
        if names == RANGE:
            result["byPitchVsLowNotch"][str(p)] = transfer(register)
        diagnostics(result["byPitch"][str(p)], register)
        for d in DURATIONS:
            group = [r for r in register if r["ms"] == d]
            stats = diagnostics(phase.statistics(group, names), group)
            result["byScore"][f"{p}-{d}"] = dict(scores=t.summarize(group, baseline="upper"),
                                                  stats=stats)
    return result


def main(work, split="lyric"):
    import parselmouth
    out = work / "out"
    out.mkdir(exist_ok=True)
    rows, filters = prompts(split)
    names = rows[0]["names"]
    t.quality96.prefetch(work)
    t.run(work, split, rows, renderer="lyric.mjs")
    measure(work, rows, split, names)
    result = summary(rows, names)
    t.bench.save(out / f"{split}.json", dict(commit=os.getenv("GITHUB_SHA"),
                 praat=parselmouth.PRAAT_VERSION, filters=filters, rows=rows, **result))
    for name in names:
        p = result["stats"][name]
        edits = {e: v["word_edits"] for e, v in result["scores"][name].items()}
        print(name, edits, "pitch failures", p["failed"], "of", p["frames"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["confirm"], ["bass"], ["range"]):
        raise ValueError("Expected WORK and optional confirm, bass, or range")
    main(Path(sys.argv[1]).resolve(), "lyric-" + sys.argv[2] if sys.argv[2:] else "lyric")
