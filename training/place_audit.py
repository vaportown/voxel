"""Measure /p/ and /k/ in sentences and two-way spelling contrasts."""
from pathlib import Path

if __package__:
    from . import clarity_audit as clarity, listening, word_audit
else:
    import clarity_audit as clarity, listening, word_audit


NAMES = ("pc2", "pc0", "pc1", "sm2", "teacher")
REPEAT = ("pc3", "pc2", "pc1", "sm2", "teacher")
GROUPS = ("onset", "coda")
SETS = (*GROUPS, "control")
ANCHORS = (("Did she leave a _ this time?", "tip", "tick"),
           ("Should I water that _ every morning?", "palm", "calm"))


def _panel(repeat):
    return word_audit._panel("replicate-lines.json" if repeat else "place-lines.json", SETS)


def sentences(*, repeat=False):
    prompts, _ = _panel(repeat)
    return [dict(index=i, set=group, text=text, names=list(REPEAT if repeat else NAMES))
            for i, (group, text) in enumerate(prompts)]


def summarize(report, *, repeat=False):
    names = REPEAT if repeat else NAMES
    if report["winner"] != names[0]:
        raise ValueError("Expected the fixed place trial")
    prompts, targets = _panel(repeat)
    return clarity.summarize_panel(report, prompts, targets, SETS, names[1:])


def pairs(*, repeat=False):
    names = REPEAT if repeat else NAMES
    rows = listening.paired_cases(names, Path(__file__).with_name("place-pairs.json"), GROUPS)
    for frame, p, k in ANCHORS:
        for target, other in ((p, k), (k, p)):
            rows.append(dict(index=len(rows), pair=len(rows) // 2, group="anchor", set="listening",
                             text=frame.replace("_", target), foil=frame.replace("_", other),
                             target=target, names=list(names)))
    # The CMUdict tests check the sound and position of each fresh target.
    for i, row in enumerate(rows):
        row["place"] = "pk"[i % 2]
        if repeat:
            row["clock"] = rows[i - i % 2]["text"]
    return rows


def _directions(block, rows):
    for name, values in block["values"].items():
        for place in ("p", "k"):
            scores = [listening.measure(r, name) for r in rows if r["place"] == place]
            values[place] = dict(sentences=len(scores), choices=sum(m > 0 for m, _ in scores),
                                 choiceTies=sum(m == 0 for m, _ in scores),
                                 hits={e: sum(hit[e] for _, hit in scores) for e in listening.ENGINES})


def _anchor(first, second, names):
    values = {}
    for name in names:
        score = listening._pair(first, second, name)
        score["hits"] = {e: score.pop(e) for e in listening.ENGINES}
        values[name] = score
    block = dict(pairs=1, sentences=2, targets=[first["target"], second["target"]], values=values)
    _directions(block, [first, second])
    return block


def contrasts(rows, *, repeat=False):
    """Keep repeated examples outside the fresh totals and bootstrap draws."""
    names = REPEAT if repeat else NAMES
    planned = pairs(repeat=repeat)
    end = len(planned) - 2 * len(ANCHORS)
    listening.validate_rows(rows[end:], names, planned[end:])
    anchors = {a["target"]: _anchor(a, b, names) for a, b in zip(rows[end::2], rows[end+1::2], strict=True)}
    fresh = rows[:end]
    report = listening.summarize_panel(fresh, names, planned[:end], GROUPS)
    _directions(report["combined"], fresh)
    for group in GROUPS:
        _directions(report[group], [r for r in fresh if r["group"] == group])
    return dict(report, anchors=anchors)
