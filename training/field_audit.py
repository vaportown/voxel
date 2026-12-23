"""Audit open recognition and raw and level-matched quality on two fixed panels."""
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from . import phase_audit as phase, vot_audit as vot
    from .recognize import distance
else:
    import phase_audit as phase
    import vot_audit as vot
    from recognize import distance


NAMES = ("fd1", "fd0", "fd2", "sm2", "teacher")
SECOND = ("fd1", "sm2", "teacher")
GROUPS = ("ordinary", "transitions")
MODEL = "11ee294cfff07eeb206d9b4e7c9f25cf74d6c3fff101d691aec4061b66865408"
RUN = "51409710008"
COMMIT = "c13dcbd9627ea02e0375bd3f9b2b1b320f74542c"


def verify():
    folder = Path(__file__).parent
    report = json.loads((folder / "field-report.json").read_bytes())
    if (not isinstance(report, dict) or not all((MODEL, RUN, COMMIT)) or
            sha256((folder / "field-model.json").read_bytes()).hexdigest() != MODEL or
            report.get("sha256") != MODEL or report.get("run") != RUN or report.get("commit") != COMMIT):
        raise ValueError("Unexpected field model or training report")
    return MODEL


def sentences(second=False):
    panels = json.loads(Path(__file__).with_name("field-lines.json").read_bytes())
    if not isinstance(panels, dict) or tuple(panels) != ("first", "second"):
        raise ValueError("Expected two field panels")
    seen = set()
    for groups in panels.values():
        if (not isinstance(groups, dict) or tuple(groups) != GROUPS or
                any(not isinstance(rows, list) or len(rows) != 24 for rows in groups.values())):
            raise ValueError("Expected two ordered groups of 24 prompts")
        for texts in groups.values():
            for text in texts:
                if (not isinstance(text, str) or not re.fullmatch(r"[A-Z][a-z]*(?: [A-Za-z][a-z]*){4,8}[.?]", text)
                        or text[:-1].lower() in seen):
                    raise ValueError("Repeated or invalid field prompt")
                seen.add(text[:-1].lower())
    groups = panels["second" if second else "first"]
    names = SECOND if second else NAMES
    return panel(groups,names)


def panel(groups,names):
    if (tuple(groups) != GROUPS or any(len(g)!=24 for g in groups.values())):
        raise ValueError("Expected two sets of 24 sentences")
    prompts = [(k, text) for k in GROUPS for text in groups[k]]
    return [dict(index=i, set=k, text=text, names=list(names)) for i, (k, text) in enumerate(prompts)]


def _block(data, levels, words, strata):
    result = phase.block(data, words, strata)
    # Apply the same paired sentence draws and the same quality denominator
    # to scores measured after matching levels and trimming edge silence.
    matched = phase.block({n: dict(v, utmos=levels[n]) for n, v in data.items()}, words, strata)
    for name, value in result["values"].items():
        value["equalEdges"] = matched["values"][name]["utmos"]
    for name, measures in result["paired"].items():
        measures["equalEdges"] = matched["paired"][name]["utmos"]
    gaps = result["teacherGap"]
    gaps["equalEdges"] = matched["teacherGap"]["utmos"]
    result["atTeacherPointEstimates"] = all(v["gap"] <= 0 for v in gaps.values())
    result["atTeacherUpperBounds"] = all(v["ci95"][1] <= 0 for v in gaps.values())

    # Fraction of the original gap closed. A regression is negative, and a
    # score beyond the teacher can exceed one. No ratio without a deficit.
    values = result["values"]
    result["gapClosure"] = {}
    for metric in gaps:
        direction = -1 if metric in phase.ENGINES else 1
        deficit = direction * (values["teacher"][metric] - values["sm2"][metric])
        gain = direction * result["paired"]["sm2"][metric]["delta"]
        result["gapClosure"][metric] = gain / deficit if deficit > 0 else None
    return result


def summarize(report, second=False):
    return measure(report, SECOND if second else NAMES, sentences(second))


def measure(report,names,prompts):
    if not isinstance(report, dict) or report.get("winner") != names[0]:
        raise ValueError("Expected the fixed field comparison")
    rows = report.get("rows")
    vot._validate(rows, prompts, "quality", names)
    words = []
    data = {n: {k: [] for k in ("utmos", *phase.ENGINES)} for n in names}
    levels = {n: [] for n in names}
    for row in rows:
        if set(row) - {"index", "set", "text", "heard", "quality", "audio"}:
            raise ValueError("Expected open recognition only")
        ref = row["text"][:-1].lower().split()
        words.append(len(ref))
        for name, metrics in data.items():
            quality = row["quality"][name]
            for key, series in (("utmos", metrics["utmos"]), ("equalEdges", levels[name])):
                value = quality.get(key) if isinstance(quality, dict) else None
                if type(value) not in (int, float) or not 1 <= value <= 5:
                    raise ValueError("Missing or invalid quality score")
                series.append(value)
            for engine in phase.ENGINES:
                metrics[engine].append(distance(ref, row["heard"][name][engine].lower().split()))
    # Keep each set of 24 sentences in its own panel and group, even
    # when combining two runs of the same comparison.
    strata = [range(i, i+24) for i in range(0, len(rows), 24)]
    groups = {k: strata[j::2] for j,k in enumerate(GROUPS)}
    if (len(rows) % 48 or not rows or
            any(rows[i]["set"] != k for k,parts in groups.items() for part in parts for i in part)):
        raise ValueError("Expected complete ordinary and transition groups")
    return dict(winner=names[0], comparison="sm2", seed=phase.SEED, draws=phase.DRAWS,
                combined=_block(data, levels, words, strata),
                **{k: _block(data, levels, words, parts) for k,parts in groups.items()})
