"""Audit unseen /p/ targets in sentences and two-way word contrasts."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import clarity_audit as clarity, listening, word_audit
else:
    import clarity_audit as clarity, listening, word_audit


NAMES = ("pv1", "pv0", "pv2", "sm2", "teacher")
GROUPS = ("onset", "coda")
SETS = (*GROUPS, "control")
FOILS = ("b", "t", "k")


MODEL = "247fc6a9727e08f44f9463e81636e9513eec237d262608405d085aa18262b0d9"


def verify():
    folder = Path(__file__).parent
    report = json.loads((folder / "labial-report.json").read_bytes())
    if (sha256((folder / "labial-model.json").read_bytes()).hexdigest() != MODEL or
            report["sha256"] != MODEL or report["run"] != "51388467399" or report["tokens"] != 360):
        raise ValueError("Unexpected labial model or training report")
    return MODEL


def _panel():
    return word_audit._panel("labial-lines.json", SETS)


def sentences():
    prompts, _ = _panel()
    return [dict(index=i, set=group, text=text, names=list(NAMES))
            for i, (group, text) in enumerate(prompts)]


def summarize(report):
    if report.get("winner") != NAMES[0]:
        raise ValueError("Expected the fixed labial trial")
    prompts, targets = _panel()
    return clarity.summarize_panel(report, prompts, targets, SETS, NAMES[1:])


def pairs():
    path = Path(__file__).with_name("labial-pairs.json")
    rows = listening.paired_cases(NAMES, path, GROUPS)
    # The CMUdict test checks the actual sounds, including spellings like chick.
    foils = json.loads(path.read_bytes())["foils"]
    if tuple(foils) != GROUPS:
        raise ValueError("Expected onset and coda foils")
    for group in GROUPS:
        labels = foils[group]
        if len(labels) != 8 or set(labels) != set(FOILS):
            raise ValueError("Expected eight foil labels per position")
        group_rows = [r for r in rows if r["group"] == group]
        for p, other, phone in zip(group_rows[::2], group_rows[1::2], labels, strict=True):
            p.update(place="p", contrast=phone)
            other.update(place=phone, contrast=phone)
    return rows


def _directions(block, rows):
    """Count each target spelling and its competitor in the open transcripts."""
    # Track movements that stop short of flipping the forced choice.
    # Only compare the same word and context, since label lengths differ.
    for name, value in block["values"].items():
        for i, side in enumerate(("p", "foil")):
            targets = rows[i::2]
            scores = [listening.measure(r, name) for r in targets]
            foil_only = dict.fromkeys(listening.ENGINES, 0)
            for row, other, (_, hits) in zip(targets, rows[1-i::2], scores, strict=True):
                for engine in listening.ENGINES:
                    words = row["heard"][name][engine].lower().split()
                    foil_only[engine] += not hits[engine] and other["target"] in words
            value[side] = dict(sentences=len(scores), choices=sum(m > 0 for m, _ in scores),
                               choiceTies=sum(m == 0 for m, _ in scores), foilOnly=foil_only,
                               hits={e: sum(hit[e] for _, hit in scores) for e in listening.ENGINES})


def _margins(rows):
    primary = NAMES[0]
    def margin(r, name):
        return listening.measure(r, name)[0]
    result = {}
    for control in ("sm2", "pv0"):
        differences = [margin(r, primary) - margin(r, control) for r in rows if r["place"] == "p"]
        result[control] = dict(median=median(differences), improved=sum(d > 0 for d in differences),
                               regressed=sum(d < 0 for d in differences))
    return result


def _subset(rows):
    """Descriptive counts only for small foil subsets. Preserve whole pairs."""
    values = {}
    for name in NAMES:
        scores = [listening._pair(a, b, name) for a, b in zip(rows[::2], rows[1::2], strict=True)]
        totals = {key: sum(s[key] for s in scores) for key in scores[0]}
        totals["hits"] = {e: totals.pop(e) for e in listening.ENGINES}
        values[name] = totals
    block = dict(pairs=len(rows) // 2, sentences=len(rows), values=values)
    _directions(block, rows)
    return block


def contrasts(rows):
    if any("clock" in r for r in rows):
        raise ValueError("Expected each spelling to use its own timing")
    report = listening.summarize_panel(rows, NAMES, pairs(), GROUPS)
    for key in ("combined", *GROUPS):
        subset = rows if key == "combined" else [r for r in rows if r["group"] == key]
        block = report[key]
        _directions(block, subset)
        block["pMarginChange"] = _margins(subset)
        block["byFoil"] = {p: _subset([r for r in subset if r["contrast"] == p]) for p in FOILS}
    return report
