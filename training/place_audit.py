"""Measure /p/ and /k/ in sentences and two-way spelling contrasts."""
from pathlib import Path

if __package__:
    from . import clarity_audit as clarity, listening, word_audit
else:
    import clarity_audit as clarity, listening, word_audit


NAMES = ("pc2", "pc0", "pc1", "sm2", "teacher")
GROUPS = ("onset", "coda")
SETS = (*GROUPS, "control")
ANCHORS = (("Did she leave a _ this time?", "tip", "tick"),
           ("Should I water that _ every morning?", "palm", "calm"))


def sentences():
    prompts, _ = word_audit._panel("place-lines.json", SETS)
    return [dict(index=i, set=group, text=text, names=list(NAMES))
            for i, (group, text) in enumerate(prompts)]


def summarize(report):
    if report["winner"] != NAMES[0]:
        raise ValueError("Expected the fixed place trial")
    prompts, targets = word_audit._panel("place-lines.json", SETS)
    return clarity.summarize_panel(report, prompts, targets, SETS, NAMES[1:])


def pairs():
    rows = listening.paired_cases(NAMES, Path(__file__).with_name("place-pairs.json"), GROUPS)
    for frame, p, k in ANCHORS:
        for target, other in ((p, k), (k, p)):
            rows.append(dict(index=len(rows), pair=len(rows) // 2, group="anchor", set="listening",
                             text=frame.replace("_", target), foil=frame.replace("_", other),
                             target=target, names=list(NAMES)))
    # The CMUdict tests check the sound and position of each fresh target.
    for i, row in enumerate(rows):
        row["place"] = "pk"[i % 2]
    return rows


def _directions(block, rows):
    for name, values in block["values"].items():
        for place in ("p", "k"):
            scores = [listening.measure(r, name) for r in rows if r["place"] == place]
            values[place] = dict(sentences=len(scores), choices=sum(m > 0 for m, _ in scores),
                                 choiceTies=sum(m == 0 for m, _ in scores),
                                 hits={e: sum(hit[e] for _, hit in scores) for e in listening.ENGINES})


def _anchor(first, second):
    values = {}
    for name in NAMES:
        score = listening._pair(first, second, name)
        score["hits"] = {e: score.pop(e) for e in listening.ENGINES}
        values[name] = score
    block = dict(pairs=1, sentences=2, targets=[first["target"], second["target"]], values=values)
    _directions(block, [first, second])
    return block


def contrasts(rows):
    """Keep repeated examples outside the fresh totals and bootstrap draws."""
    planned = pairs()
    end = len(planned) - 2 * len(ANCHORS)
    listening.validate_rows(rows[end:], NAMES, planned[end:])
    anchors = {a["target"]: _anchor(a, b) for a, b in zip(rows[end::2], rows[end+1::2], strict=True)}
    fresh = rows[:end]
    report = listening.summarize_panel(fresh, NAMES, planned[:end], GROUPS)
    _directions(report["combined"], fresh)
    for group in GROUPS:
        _directions(report[group], [r for r in fresh if r["group"] == group])
    return dict(report, anchors=anchors)
