"""Run paired transcription and naturalness probes after development."""
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import sys

if __package__:
    from . import clarity_audit, phone_select, phase, phase_select, shape, shape_audit, shape_compare, tournament as t
    from . import word_audit, word_select, flow_select, flow_audit, listening, bar_audit, jet_audit, place_audit, labial_audit, stop_wave_audit, vot_audit, feedback_audit, feedback_repeat, field_audit, resynthesis, protect, nuclei
else:
    import clarity_audit, phone_select, phase, phase_select, shape, shape_audit, shape_compare, tournament as t
    import word_audit, word_select, flow_select, flow_audit, listening, bar_audit, jet_audit, place_audit, labial_audit, stop_wave_audit, vot_audit, feedback_audit, feedback_repeat, field_audit, resynthesis, protect, nuclei


FAMILIES = {"flow": ("passage", "listening", "flowcheck"),
            "cycle": ("cycletext", "cyclepairs", "cyclecheck")}
FLOW = {lane: family for family, lanes in FAMILIES.items() for lane in lanes}
RESYNTHESIS = {"fieldvocoder": "resynthesis", "fieldrebuild": "rebuild", "fieldrestore": "restore"}
FIXED = {**dict.fromkeys((*nuclei.PANELS, "fieldrepeat"), "nuclei"),
         **dict.fromkeys((*protect.PANELS, "fieldregress"), "protect"),
         **dict.fromkeys(RESYNTHESIS, "resynthesis"), "fieldback": "resynthesis", "fieldtext": "field", "fieldconfirm": "fieldconfirm", "fieldcheck": "field",
         "feedbackrepeat": "feedbackrepeat", "feedbackhalf": "feedbackrepeat",
         "feedbacktext": "feedback", "feedbackcheck": "feedback",
         "votlate": "later", "votback": "later",
         "vottext": "vot", "votchoices": "vot", "votcheck": "vot",
         "wavetext": "wave", "wavepairs": "wave", "wavecheck": "wave",
         "labialtext": "labial", "labialpairs": "labial", "labialcheck": "labial",
         "transferplace": "clock", "clockpairs": "clock", "clockcheck": "clock",
         "placetext": "place", "placepairs": "place", "placecheck": "place",
         "shared": "shared", "barpairs": "bar", "barcheck": "bar", "jetpairs": "jet", "jetcheck": "jet"}
JET_NAMES = ["jt6", *(f"jt{i}" for i in range(6)), "sm2", "teacher"]
BAR_NAMES = ["vb1", "vb0", "vb2", "vb3", "sm2", "teacher"]
PAIRS = tuple(lanes[1] for lanes in FAMILIES.values()) + ("barpairs", "jetpairs", "placepairs", "clockpairs", "labialpairs", "wavepairs", "votchoices")
FRESH = (*PAIRS, *nuclei.PANELS, *protect.PANELS, *RESYNTHESIS, "fieldtext", "fieldconfirm", "feedbackrepeat", "feedbacktext", "votlate", "vottext", "wavetext", "labialtext", "transferplace", "placetext", "shared", "passage", "cycletext", "held", "holdback", "newtext", "words")
REGRESSION = ("fieldrepeat", "fieldregress", "fieldback", "fieldcheck", "feedbackhalf", "feedbackcheck", "votback", "votcheck", "wavecheck", "labialcheck", "clockcheck", "placecheck", "jetcheck", "barcheck", "flowcheck", "cyclecheck", "again", "recheck", "backtest", "wordcheck")


def options(lane):
    if lane not in FRESH + REGRESSION:
        raise ValueError("Unknown comparison")
    if lane in FLOW or lane in FIXED:
        return dict(flow=lane)
    return dict(holdback=lane in ("holdback", "recheck"),
                clarity=lane in ("newtext", "backtest"), words=lane in ("words", "wordcheck"))


def verify(work, holdback=False, *, clarity=False, words=False, flow=None):
    pins = shape.verify(work)
    pins["dynamic"] = sha256((work / "out/dynamic.json").read_bytes()).hexdigest()
    if flow in FIXED:
        # Set the regression candidate before measuring the contextual contrasts.
        first = {"jet": JET_NAMES, "bar": BAR_NAMES, "shared": flow_audit.SHARED,
                 "place": place_audit.NAMES, "clock": place_audit.REPEAT,
                 "labial": labial_audit.NAMES, "wave": stop_wave_audit.NAMES,
                 "nuclei": nuclei.NAMES, "protect": protect.NAMES, "resynthesis": resynthesis.NAMES, "field": field_audit.NAMES, "fieldconfirm": field_audit.SECOND,
                 "feedbackrepeat": feedback_repeat.NAMES, "feedback": feedback_audit.NAMES,
                 "vot": vot_audit.NAMES, "later": vot_audit.LATER}[FIXED[flow]][0]
        if (pins != t.load(t.HERE, "shape-shortlist")["sha256"] or
                sha256((work / "out/broad-net.json").read_bytes()).hexdigest() != phone_select.BROAD):
            raise ValueError("Unexpected speech models for fixed comparison")
        lock = dict(winner=first, comparison="sm2", run="fixed-" + FIXED[flow],
                    sha256={**pins, "broad-net": phone_select.BROAD})
        if FIXED[flow] in ("nuclei", "protect", "resynthesis", "field", "fieldconfirm"):
            lock["field"] = field_audit.verify()
        if FIXED[flow] in ("feedback", "feedbackrepeat"):
            lock["feedback"] = feedback_audit.verify()
        if FIXED[flow] == "vot":
            lock["vot"] = vot_audit.verify()
        if FIXED[flow] == "wave":
            lock["wave"] = stop_wave_audit.verify()
        if FIXED[flow] == "labial":
            lock["labial"] = labial_audit.verify()
        if flow == "shared":
            if sha256((t.HERE / "cycle-net.json").read_bytes()).hexdigest() != flow_select.NET:
                raise ValueError("Wrong periodicity model")
            lock["periodicity"] = flow_select.NET
        t.bench.save(work / "out/locked.json", lock)
        return lock["winner"], lock["comparison"]
    if flow:
        return flow_select.verify(work, pins, FLOW[flow])
    if words:
        return word_select.verify(work, pins)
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


def confirm_cases(winner, holdback=False, *, clarity=False, words=False, flow=None):
    if flow in nuclei.PANELS:
        return nuclei.sentences(flow)
    if flow in protect.PANELS:
        return protect.sentences(flow)
    if flow in RESYNTHESIS:
        return resynthesis.sentences(RESYNTHESIS[flow])
    if flow in ("fieldtext", "fieldconfirm"):
        return field_audit.sentences(second=flow == "fieldconfirm")
    if flow == "feedbackrepeat":
        return feedback_repeat.sentences()
    if flow == "feedbacktext":
        return feedback_audit.sentences()
    if flow in ("votlate", "vottext"):
        return vot_audit.sentences(later=flow == "votlate")
    if flow == "votchoices":
        return vot_audit.choices()
    if flow == "wavetext":
        return stop_wave_audit.sentences()
    if flow == "wavepairs":
        return stop_wave_audit.pairs()
    if flow == "labialtext":
        return labial_audit.sentences()
    if flow == "labialpairs":
        return labial_audit.pairs()
    if flow in ("placetext", "transferplace"):
        return place_audit.sentences(repeat=flow == "transferplace")
    if flow in ("placepairs", "clockpairs"):
        return place_audit.pairs(repeat=flow == "clockpairs")
    if flow == "shared":
        return [dict(index=i, set=g, text=text, names=list(flow_audit.SHARED))
                for i, (g, text) in enumerate(flow_audit.manifest("dispersion"))]
    if flow == "jetpairs":
        return jet_audit.cases(JET_NAMES)
    if flow == "barpairs":
        return bar_audit.cases(BAR_NAMES)
    if flow in PAIRS:
        return listening.cases([winner, *flow_audit.CONTROLS])
    if flow:
        controls, panel = flow_audit.CONTROLS, flow_audit.manifest(FLOW[flow])
    elif clarity or words:
        audit = word_audit if words else clarity_audit
        controls, panel = audit.CONTROLS, audit.manifest()
    else:
        controls, panel = shape_audit.controls(holdback), shape_audit.manifest(holdback)
    names = [winner, *controls]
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


def confirm_report(winner, rows, holdback=False, *, clarity=False, words=False, flow=None):
    if flow in ("placepairs", "clockpairs"):
        # Validate all rows together but exclude the two motivating
        # examples and their foils from every fresh aggregate.
        contrasts = place_audit.contrasts(rows, repeat=flow == "clockpairs")
        end = contrasts["combined"]["sentences"]
        rows, anchors = rows[:end], rows[end:]
    quality = phase.means(rows)
    baseline = flow_audit.CONTROLS[0] if flow else word_audit.CONTROLS[0] if words else "m4"
    report = dict(winner=winner, rows=rows, quality=quality, scores=t.summarize(rows, baseline=baseline))
    if flow in PAIRS or flow == "feedbackrepeat":
        if flow == "feedbackrepeat":
            report["audit"] = feedback_repeat.summarize(report)
        elif flow in ("placepairs", "clockpairs"):
            report.update(audit=contrasts, anchorRows=anchors)
        elif flow == "votchoices":
            report["audit"] = vot_audit.contrasts(rows)
        elif flow == "wavepairs":
            report["audit"] = stop_wave_audit.contrasts(rows)
        elif flow == "labialpairs":
            report["audit"] = labial_audit.contrasts(rows)
        elif flow == "jetpairs":
            report["audit"] = jet_audit.summarize(rows, JET_NAMES)
        elif flow == "barpairs":
            report["audit"] = bar_audit.summarize(rows, BAR_NAMES)
        else:
            report["audit"] = listening.summarize(rows, [winner, *flow_audit.CONTROLS])
        # Sentence-level draws would split paired spellings or contexts.
        for results in report["scores"].values():
            for metrics in results.values():
                metrics.pop("paired", None)
    elif flow in nuclei.PANELS:
        report["audit"] = field_audit.measure(report, nuclei.NAMES, nuclei.sentences(flow))
    elif flow in protect.PANELS:
        report["audit"] = field_audit.measure(report, protect.NAMES, protect.sentences(flow))
    elif flow in RESYNTHESIS:
        report["audit"] = resynthesis.summarize(report, RESYNTHESIS[flow])
    elif flow in ("fieldtext", "fieldconfirm"):
        report["audit"] = field_audit.summarize(report, second=flow == "fieldconfirm")
    elif flow == "feedbacktext":
        report["audit"] = feedback_audit.summarize(report)
    elif flow in ("votlate", "vottext"):
        report["audit"] = vot_audit.summarize(report, later=flow == "votlate")
    elif flow == "wavetext":
        report["audit"] = stop_wave_audit.summarize(report)
    elif flow == "labialtext":
        report["audit"] = labial_audit.summarize(report)
    elif flow in ("placetext", "transferplace"):
        report["audit"] = place_audit.summarize(report, repeat=flow == "transferplace")
    elif flow == "shared":
        report["audit"] = flow_audit.shared_summary(report)
    elif flow:
        report["audit"] = flow_audit.summarize(report, FLOW[flow])
    elif clarity or words:
        audit = word_audit if words else clarity_audit
        report["audit"] = audit.summarize(report)
    else:
        report["audit"] = shape_audit.summarize(report, holdback)
    report["equalEdges"] = {n: fmean(r["quality"][n]["equalEdges"] for r in rows) for n in quality}
    print("Paired", report["audit"]["combined"]["values"], "Matched levels", report["equalEdges"])
    return report


def confirm(work, winner, holdback=False, *, clarity=False, words=False, flow=None):
    cases = confirm_cases(winner, holdback, clarity=clarity, words=words, flow=flow)
    rows = t.run(work, "fresh", cases, renderer="shape-render.mjs")
    rate(work, rows)
    return confirm_report(winner, rows, holdback, clarity=clarity, words=words, flow=flow)


def regression_cases(work, winner, comparison):
    # Assign the baseline sentinels in each complete group before splitting rows.
    cases = []
    cohort = [winner, "vc1", comparison] if winner == "pr1" else [winner, comparison]
    if winner == "nj1":
        cohort = list(nuclei.REPEAT)
    for rows in t.previous(work / "cache").values():
        for i, row in enumerate(rows):
            row["names"] = cohort + (["base"] if i in (0, len(rows)//2, len(rows)-1) else [])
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
    settings = options(lane)
    fresh = lane in FRESH
    winner, comparison = verify(work, **settings)
    t.quality96.prefetch(work, reference=fresh)
    data = confirm(work, winner, **settings) if fresh else regression(work, winner, comparison)
    data["selectionRun"] = t.load(work / "out", "locked")["run"]
    phase.save(work, lane, data)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
