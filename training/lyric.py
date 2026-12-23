"""Measure fractional harmonic removal on new lyrics at two pitches and durations."""
import json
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


def prompts(split="lyric"):
    panel = json.loads(subprocess.check_output(["node", "lyric.mjs", "grid", split], cwd=t.HERE))
    filters = panel["filters"]
    names = (*NAMES[:2], *filters)
    rows = panel["rows"]
    lyrics = [r["text"] for r in rows[:12]]
    expected = [(text, p, d) for p in PITCHES for d in DURATIONS for text in lyrics]
    if (names != (NAMES if split == "lyric" else (*NAMES[:2], "lowNotch")) or len(set(lyrics)) != 12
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


def summary(rows, names=NAMES):
    result = phase.summary(rows, names)
    result["vsUpper"] = {n: {e: rescore.compare(rows, n, "upper", e) for e in t.bench.ENGINES}
                         for n in names[2:]}
    diagnostics(result["stats"], rows)
    result["byScore"] = {}
    for p in PITCHES:
        register = [r for r in rows if r["pitch"] == p]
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
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["confirm"]):
        raise ValueError("Expected WORK and optional confirm")
    main(Path(sys.argv[1]).resolve(), "lyric-confirm" if sys.argv[2:] else "lyric")
