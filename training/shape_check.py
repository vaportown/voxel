"""Run paired transcription and naturalness probes after development."""
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import sys

if __package__:
    from . import clarity_audit, phone_select, phase, phase_select, shape, shape_audit, shape_compare, tournament as t
else:
    import clarity_audit, phone_select, phase, phase_select, shape, shape_audit, shape_compare, tournament as t


def verify(work, holdback=False, *, clarity=False):
    pins = shape.verify(work)
    pins["dynamic"] = sha256((work / "out/dynamic.json").read_bytes()).hexdigest()
    if clarity:
        return phone_select.verify(work, pins)
    decision = t.load(t.HERE, "shape-selection")
    names = (decision["winner"], decision["comparison"])
    if (pins != decision["sha256"] or names[0] == names[1] or
            phase_select.decision(decision["development"]) != names[0]):
        raise ValueError("Mismatched finalists or model pins")
    if holdback:
        decision = t.load(t.HERE, "shape-range")
        winner = decision["winner"]
        if (not winner or pins != decision["sha256"] or decision["run"] != shape_compare.RANGE_RUN
                or shape_compare.choose(decision["development"]) != winner):
            raise ValueError("Wrong follow-up selection")
        names = (winner, "m4")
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


def confirm_cases(winner, holdback=False, *, clarity=False):
    names = [winner, *(clarity_audit.CONTROLS if clarity else shape_audit.controls(holdback))]
    panel = clarity_audit.manifest() if clarity else shape_audit.manifest(holdback)
    return [dict(index=i, set=group, text=text, names=names)
            for i, (group, text) in enumerate(panel)]


def rate(work, rows):
    """Use local render positions for audio files and preserve global prompt indices."""
    import numpy as np
    phase.rating(work, "fresh", rows, range(len(rows)))
    predict = phase.lab_quality.predictor(work)
    for i, r in enumerate(rows):
        for name in r["heard"]:
            pcm = np.fromfile(work / f"fresh-{i}-{name}.f32", dtype="<f4")
            r["quality"][name]["equalEdges"] = predict(phase.lab_quality.wave16(equal_edges(pcm)))


def confirm_report(winner, rows, holdback=False, *, clarity=False):
    quality = phase.means(rows)
    report = dict(winner=winner, rows=rows, quality=quality, scores=t.summarize(rows, baseline="m4"))
    report["audit"] = clarity_audit.summarize(report) if clarity else shape_audit.summarize(report, holdback)
    report["equalEdges"] = {n: fmean(r["quality"][n]["equalEdges"] for r in rows) for n in quality}
    print("Paired", report["audit"]["combined"]["values"], "Matched levels", report["equalEdges"])
    return report


def confirm(work, winner, holdback=False, *, clarity=False):
    cases = confirm_cases(winner, holdback, clarity=clarity)
    rows = t.run(work, "fresh", cases, renderer="shape-render.mjs")
    rate(work, rows)
    return confirm_report(winner, rows, holdback, clarity=clarity)


def regression_cases(work, winner, comparison):
    # Assign the baseline sentinels in each complete group before splitting rows.
    cases = []
    for rows in t.previous(work / "cache").values():
        for i, row in enumerate(rows):
            row["names"] = [winner, comparison] + (["base"] if i in (0, len(rows)//2, len(rows)-1) else [])
            cases.append(row)
    return cases


def regression_report(winner, comparison, rows):
    groups = {k: [] for k in t.REGRESSION}
    for row in rows:
        groups[row["set"]].append(row)
    return dict(winner=winner, comparison=comparison, rows=rows,
                scores={k: t.summarize(r) for k, r in groups.items()},
                costs={n: phase.lab.cost(rows, n) for n in (winner, comparison, "base")})


def regression(work, winner, comparison):
    t.check(work / "cache")
    cases = regression_cases(work, winner, comparison)
    rows = t.run(work, "regression", cases, renderer="shape-render.mjs")
    return regression_report(winner, comparison, rows)


def main(work, lane):
    if lane not in ("held", "again", "holdback", "recheck", "newtext", "backtest"):
        raise ValueError("Unknown comparison")
    holdback = lane in ("holdback", "recheck")
    fresh = lane in ("held", "holdback", "newtext")
    clarity = lane in ("newtext", "backtest")
    winner, comparison = verify(work, holdback, clarity=clarity)
    t.quality96.prefetch(work, reference=fresh)
    data = confirm(work, winner, holdback, clarity=clarity) if fresh else regression(work, winner, comparison)
    data["selectionRun"] = t.load(work / "out", "locked")["run"]
    phase.save(work, lane, data)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
