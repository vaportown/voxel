"""Score the fixed four-stop waveform model on new sentences and paired words."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import clarity_audit as clarity, listening, word_audit
else:
    import clarity_audit as clarity, listening, word_audit


NAMES = ("sw1", "sw0", "sw2", "sm2", "teacher")
GROUPS = ("onset", "coda")
STOPS = "pbtk"
MODEL = "1a4cf622daa333296a7c4662f290a0885604173deafe20c626eb175903622ee3"


def verify():
    folder = Path(__file__).parent
    report = json.loads((folder / "stop-wave-report.json").read_bytes())
    if (sha256((folder / "stop-wave-model.json").read_bytes()).hexdigest() != MODEL or
            report["sha256"] != MODEL or report["run"] != "51393324960" or report["tokens"] != 360 or
            report["commit"] != "8f9f7f5a63658a96994661e05a8a228dc4ad46c7" or report["steps"] != 5 or
            any(report["validation"][s]["tokens"] != 60 for s in GROUPS)):
        raise ValueError("Unexpected stop waveform model or training report")
    return MODEL


def _panel():
    return word_audit._panel("stop-wave-lines.json", (*GROUPS, "control"))


def sentences():
    prompts, _ = _panel()
    return [dict(index=i, set=g, text=t, names=list(NAMES)) for i, (g, t) in enumerate(prompts)]


def summarize(report):
    prompts, labels = _panel()
    if report["winner"] != NAMES[0]:
        raise ValueError("Expected the fixed waveform comparison")
    result = clarity.summarize_panel(report, prompts, labels, (*GROUPS, "control"), NAMES[1:])
    # Per-stop counts are descriptive. Only four words per position and stop.
    for key in ("combined", *GROUPS):
        for name, value in result[key]["values"].items():
            value["stopHits"] = {}
            for j, symbol in enumerate(STOPS):
                indices = [i for i, (g, _) in enumerate(prompts)
                           if g in GROUPS and key in (g, "combined") and i % 4 == j]
                value["stopHits"][symbol] = {
                    e: sum(labels[i] in report["rows"][i]["heard"][name][e].lower().split() for i in indices)
                    for e in listening.ENGINES}
    return result


def pairs():
    path = Path(__file__).with_name("stop-wave-pairs.json")
    labels = json.loads(path.read_bytes())["stops"]
    rows = listening.paired_cases(NAMES, path, GROUPS)
    expected = {a+b for j, a in enumerate(STOPS) for b in STOPS[j+1:]}
    for group in GROUPS:
        directions = labels[group]
        if (set(directions) != expected or
                Counter("".join(directions)) != Counter(STOPS*4)):
            raise ValueError("Expected all six contrasts and four words per stop")
        items = [r for r in rows if r["group"] == group]
        for row, symbol in zip(items, "".join(directions), strict=True):
            row["stop"] = symbol
    return rows


def contrasts(rows):
    if any("clock" in r for r in rows):
        raise ValueError("Expected each word to follow its own timing")
    report = listening.summarize_panel(rows, NAMES, pairs(), GROUPS)
    for key in ("combined", *GROUPS):
        subset = [r for r in rows if key in ("combined", r["group"])]
        for name, value in report[key]["values"].items():
            value["byStop"] = {}
            for symbol in STOPS:
                trials = [r for r in subset if r["stop"] == symbol]
                scores = [listening.measure(r, name) for r in trials]
                value["byStop"][symbol] = dict(
                    trials=len(trials), choices=sum(d > 0 for d, _ in scores),
                    ties=sum(d == 0 for d, _ in scores),
                    hits={e: sum(h[e] for _, h in scores) for e in listening.ENGINES})
        # Compare the change on identical label pairs, never raw costs
        # across words of different length.
        for name, stats in report[key]["paired"].items():
            changes = [listening.measure(r, NAMES[0])[0] - listening.measure(r, name)[0] for r in subset]
            stats["margin"] = dict(median=median(changes), improved=sum(d > 0 for d in changes),
                                   regressed=sum(d < 0 for d in changes))
    return report
