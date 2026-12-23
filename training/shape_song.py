"""Compare two fixed harmonic mixes to the three-tap singing correction."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import phase_song as phase, rescore, tournament as t
else:
    import phase_song as phase
    import rescore
    import tournament as t

NAMES = (phase.BASE, "upper", "hybrid", "harmonic")


def prompts():
    rows = json.loads(subprocess.check_output(["node", "shape-song.mjs", "grid"], cwd=t.HERE))
    lyrics = [r["text"] for r in rows[:12]]
    expected = [(text, pitch, ms) for pitch in (53, 65) for ms in (270, 560) for text in lyrics]
    if (len(set(lyrics)) != 12 or [r["index"] for r in rows] != list(range(48))
            or [(r["text"], r["pitch"], r["ms"]) for r in rows] != expected):
        raise ValueError("Expected twelve new lyrics at both pitches and tempos")
    for row in rows:
        row.update(set="melody", names=NAMES)
    return rows


def directional(stats, rows):
    for name in NAMES:
        offsets = [1200 * math.log2(target / f) for row in rows
                   for target, f in zip(row["targets"], row["tracks"][name], strict=True) if f > 0]
        stats[name].update(half=sum(abs(v - 1200) <= 100 for v in offsets),
                           third=sum(abs(v - 1200 * math.log2(3)) <= 100 for v in offsets))
    return stats


def summary(rows):
    result = phase.summary(rows, NAMES)
    result["vsUpper"] = {
        n: {e: rescore.compare(rows, n, "upper", e) for e in t.bench.ENGINES}
        for n in NAMES[2:]
    }
    directional(result["stats"], rows)
    result["byScore"] = {}
    for pitch in (53, 65):
        directional(result["byPitch"][str(pitch)], [r for r in rows if r["pitch"] == pitch])
        for ms in (270, 560):
            group = [r for r in rows if r["pitch"] == pitch and r["ms"] == ms]
            scores = t.summarize(group, baseline="upper")
            stats = directional(phase.statistics(group, NAMES), group)
            result["byScore"][f"{pitch}-{ms}"] = dict(scores=scores, stats=stats)
    return result


def main(work):
    import parselmouth
    out = work / "out"
    out.mkdir(exist_ok=True)
    rows = prompts()
    t.quality96.prefetch(work)
    t.run(work, "melody", rows, renderer="shape-song.mjs")
    phase.measure(work, "melody", rows, NAMES)
    result = summary(rows)
    print("Melody", result["stats"], flush=True)
    t.bench.save(out / "melody.json", dict(commit=os.getenv("GITHUB_SHA"),
                 praat=parselmouth.PRAAT_VERSION, rows=rows, **result))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
