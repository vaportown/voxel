"""Run paired transcription and naturalness probes after development."""
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import sys

if __package__:
    from . import phase, phase_select, shape, shape_audit, tournament as t
else:
    import phase, phase_select, shape, shape_audit, tournament as t


def verify(work):
    pins = shape.verify(work)
    pins["dynamic"] = sha256((work / "out/dynamic.json").read_bytes()).hexdigest()
    decision = t.load(t.HERE, "shape-selection")
    names = (decision["winner"], decision["comparison"])
    if (pins != decision["sha256"] or names[0] == names[1] or
            phase_select.decision(decision["development"]) != names[0]):
        raise ValueError("Mismatched finalists or model pins")
    t.bench.save(work / "out/locked.json", decision)
    return names


def equal_edges(pcm):
    """Keep internal pauses and equalize active levels with 150 ms on each side."""
    import numpy as np
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 480)[::240]
    energy = np.mean(frames ** 2, axis=1)
    active = np.flatnonzero(energy >= energy.max() * 10 ** -4.2)
    if not active.size or not energy.max() > 0:
        raise ValueError("Silent speech")
    audio = pcm[active[0]*240:(active[-1]+2)*240].copy()
    audio *= min(.05 / np.sqrt(energy[active].mean()), .98 / np.max(np.abs(audio)))
    fade = np.linspace(0, 1, 120)
    audio[:120] *= fade
    audio[-120:] *= fade[::-1]
    return np.pad(audio, 3600)


def confirm(work, winner):
    import numpy as np
    names = [winner, *shape_audit.CONTROLS]
    cases = [dict(index=i, set=group, text=text, names=names)
             for i, (group, text) in enumerate(shape_audit.manifest())]
    rows = t.run(work, "fresh", cases, renderer="shape-render.mjs")
    quality = phase.rating(work, "fresh", rows, range(len(rows)))
    report = dict(winner=winner, rows=rows, quality=quality, scores=t.summarize(rows, baseline="m4"))
    report["audit"] = shape_audit.summarize(report)
    predict = phase.lab_quality.predictor(work)
    for i, r in enumerate(rows):
        for name in names:
            pcm = np.fromfile(work / f"fresh-{i}-{name}.f32", dtype="<f4")
            r["quality"][name]["equalEdges"] = predict(phase.lab_quality.wave16(equal_edges(pcm)))
    report["equalEdges"] = {n: fmean(r["quality"][n]["equalEdges"] for r in rows) for n in names}
    print("Paired", report["audit"]["combined"]["values"], "Matched levels", report["equalEdges"])
    return report


def regression(work, winner, comparison):
    t.check(work / "cache")
    groups = t.previous(work / "cache")
    cases = []
    for rows in groups.values():
        for i, row in enumerate(rows):
            row["names"] = [winner, comparison] + (["base"] if i in (0, len(rows)//2, len(rows)-1) else [])
            cases.append(row)
    t.run(work, "regression", cases, renderer="shape-render.mjs")
    return dict(winner=winner, comparison=comparison, rows=cases,
                scores={k: t.summarize(r) for k, r in groups.items()},
                costs={n: phase.lab.cost(cases, n) for n in (winner, comparison, "base")})


def main(work, lane):
    if lane not in ("held", "again"):
        raise ValueError("Unknown comparison")
    winner, comparison = verify(work)
    t.quality96.prefetch(work, reference=lane == "held")
    data = confirm(work, winner) if lane == "held" else regression(work, winner, comparison)
    data["selectionRun"] = t.load(work / "out", "locked")["run"]
    phase.save(work, lane, data)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
