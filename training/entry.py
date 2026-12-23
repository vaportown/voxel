"""Compare vowel entries on the retired range panel and confirm one on new lyrics."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

if __package__:
    from . import lab_pitch, lyric, rescore, shape_anchor, tournament as t
else:
    import lab_pitch, lyric, rescore, shape_anchor, tournament as t

BASE = "fullDepth"
NAMES = (BASE, "sonorant", "gentleEntry", "fullEntry")
PANELS = {"entry": ("lyric-range", NAMES), "entry-confirm": ("lyric-landing", (BASE, "fullEntry"))}
# Ordered lyrics, scores, and both fullDepth transcripts from the range run.
REFERENCE = "70de6a5cc0506133b50bbfd941572047a23d4fed6d5ddac693cdf01fb355616c"


def prompts(split="entry"):
    source, names = PANELS[split]
    command = ["node", "entry.mjs", "grid"]
    if split != "entry":
        command.append(split)
    panel = json.loads(subprocess.check_output(command, cwd=t.HERE))
    previous, _ = lyric.prompts(source)
    expected = [{key: row[key] for key in ("text", "pitch", "ms", "index")} for row in previous]
    if panel["rows"] != expected or tuple(panel["filters"]) != names[1:]:
        raise ValueError("Expected the selected lyric scores and entry filters")
    return [dict(r, set=split, names=names) for r in expected], panel["filters"]


def baseline_check(rows):
    items = [[r["text"], r["pitch"], r["ms"], r["heard"][BASE]] for r in rows]
    actual = sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    return dict(expected=REFERENCE, actual=actual, matches=actual == REFERENCE)


def measure(work, rows, split="entry"):
    import numpy as np
    _, names = PANELS[split]
    lyric.measure(work, rows, split, names)
    for part in range(t.bench.PARTS):
        info = t.load(work, f"{split}-{part}-audio")
        for i in range(part, len(rows), t.bench.PARTS):
            take = info[str(i)]
            attacks = rows[i]["attacks"] = take["attacks"]
            if not attacks:
                continue
            centers = np.array([a["time"] for a in attacks])
            clock = np.array([a["oscillator"] for a in attacks])
            sample = np.rint(centers * 24000)
            if (not np.all((sample >= 480) & (sample + 480 <= take["samples"]))
                    or not np.all(np.diff(sample) > 0) or not np.all((clock > 0) & np.isfinite(clock))):
                raise ValueError("Expected ordered 40 ms attack windows with a voiced oscillator")
            # Praat follows the entire take. The second tracker judges each
            # window independently. Neither tracker receives the note target.
            for a in attacks:
                a.update(praat={}, local={})
            for name in names:
                pcm = np.fromfile(work / f"{split}-{i}-{name}.f32", dtype="<f4")
                praat = lab_pitch.track(pcm, centers)
                local = shape_anchor.local(pcm, centers, clock)["hz"]
                for a, hz, independent in zip(attacks, praat, local, strict=True):
                    a["praat"][name] = float(hz)
                    a["local"][name] = independent


def attack_stats(rows, name):
    attacks = [a for row in rows for a in row["attacks"]]

    def count(tracker, reference):
        cents = []
        for attack in attacks:
            hz, target = attack[tracker][name], attack[reference]
            if not 0 <= hz < math.inf or not 0 < target < math.inf:
                raise ValueError("Invalid attack frequency")
            if hz:
                cents.append(abs(1200 * math.log2(hz / target)))
        misses = len(attacks) - len(cents)
        gross = sum(c > 600 for c in cents)
        return dict(frames=len(attacks), voiced=len(cents), missing=misses, gross=gross,
                    failed=gross + misses, octave=sum(abs(c - 1200) <= 100 for c in cents),
                    medianCents=median(cents) if cents else None)

    # On glides the 40 ms oscillator average can differ from the written pitch.
    return {key: dict(**count(key, "target"), vsOscillator=count(key, "oscillator"))
            for key in ("praat", "local")}


def statistics(rows, names=NAMES):
    import numpy as np
    targets = np.concatenate([r["targets"] for r in rows])
    tracks = {n: np.concatenate([r["tracks"][n] for r in rows]) for n in names}
    active = np.all(np.stack(list(tracks.values())) > 0, axis=0)
    stats = {}
    for n, hz in tracks.items():
        stats[n] = dict(**lab_pitch.summarize(hz, targets),
                        matched=lab_pitch.summarize(hz[active], targets[active]),
                        medianOddHalfDb=median(x for r in rows for x in r["oddHalfDb"][n]),
                        maxSustainDeltaDb=max(abs(r["audio"][n]["sustainDb"] -
                                                  r["audio"][BASE]["sustainDb"]) for r in rows),
                        attacks=attack_stats(rows, n))
    return lyric.diagnostics(stats, rows)


def comparisons(rows, names=NAMES):
    # Some lyrics may have no eligible transition. Only draw paired attack
    # intervals when each lyric contributes at least one window.
    onsets = []
    for r in rows:
        windows = r["attacks"]
        if windows:
            onsets.append(dict(text=r["text"], targets=[a["target"] for a in windows],
                               tracks={n: [a["praat"][n] for a in windows] for n in names},
                               local={n: dict(hz=[a["local"][n] for a in windows]) for n in names}))

    def paired(group, name):
        return dict(praat=lyric.pitch_comparison(group, name, baseline=BASE),
                    local=lyric.pitch_comparison(group, name, baseline=BASE, local=True))

    complete = len({r["text"] for r in onsets}) == 12
    return {n: dict(**paired(rows, n), attacks=paired(onsets, n) if complete else None,
                    **{e: rescore.compare(rows, n, BASE, e) for e in t.bench.ENGINES})
            for n in names[1:]}


def summary(rows, split="entry"):
    _, names = PANELS[split]
    scores = t.summarize(rows, baseline=BASE)
    for engines in scores.values():
        for metrics in engines.values():
            metrics.pop("paired", None)  # Use only intervals grouped by lyric.
    result = dict(scores=scores, stats=statistics(rows, names), vsFullDepth=comparisons(rows, names),
                  byPitch={}, byPitchVsFullDepth={})
    if split == "entry":
        result["baselineCheck"] = baseline_check(rows)
    for pitch in lyric.PITCHES:
        group = [r for r in rows if r["pitch"] == pitch]
        result["byPitch"][str(pitch)] = statistics(group, names)
        result["byPitchVsFullDepth"][str(pitch)] = comparisons(group, names)
    return result


def main(work, split="entry"):
    import parselmouth
    out = work / "out"
    out.mkdir(exist_ok=True)
    rows, filters = prompts(split)
    t.quality96.prefetch(work)
    t.run(work, split, rows, renderer="entry.mjs")
    measure(work, rows, split)
    result = summary(rows, split)
    t.bench.save(out / f"{split}.json", dict(commit=os.getenv("GITHUB_SHA"), rows=rows,
                 praat=parselmouth.PRAAT_VERSION, filters=filters, panel=PANELS[split][0], **result))
    if "baselineCheck" in result:
        print("Baseline transcript check", result["baselineCheck"], flush=True)
    for name, stats in result["stats"].items():
        print(name, "sustained failures", stats["failed"], "of", stats["frames"],
              "attacks", stats["attacks"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["confirm"]):
        raise ValueError("Expected WORK and optional confirm")
    main(Path(sys.argv[1]).resolve(), "entry-confirm" if sys.argv[2:] else "entry")
