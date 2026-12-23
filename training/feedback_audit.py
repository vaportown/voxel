"""Evaluate fixed feedback candidates on open speech, with a separate CTC diagnostic."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from statistics import median, quantiles

if __package__:
    from . import phase_audit as phase, vot_audit as vot
    from .recognize import distance
else:
    import phase_audit as phase
    import vot_audit as vot
    from recognize import distance


NAMES = ("fb1", "fb0", "fb2", "sm2", "teacher")
GROUPS = dict(p=32, control=16)
MODEL = "af57f07f2be1b324697d1e38a58ed28be937f7fa8196273804b7e88a30981ee5"
RUN = "51403881843"
COMMIT = "ce638a731ad152977f9565c5534f4fb764ff94be"


def verify():
    folder = Path(__file__).parent
    report = json.loads((folder / "feedback-report.json").read_bytes())
    if (sha256((folder / "feedback-model.json").read_bytes()).hexdigest() != MODEL or
            report.get("sha256") != MODEL or report.get("run") != RUN or report.get("commit") != COMMIT):
        raise ValueError("Unexpected feedback model or training report")
    return MODEL


def _panel():
    groups = json.loads(Path(__file__).with_name("feedback-lines.json").read_bytes())
    if (not isinstance(groups, dict) or tuple(groups) != tuple(GROUPS) or
            any(not isinstance(groups[g], list) or len(groups[g]) != n for g, n in GROUPS.items())):
        raise ValueError("Expected 32 /p/ sentences and 16 controls")
    prompts, targets = [], []
    for group, rows in groups.items():
        for row in rows:
            if (not isinstance(row, dict) or row.keys() != {"text", "target"} or
                    not isinstance(row["target"], str) or not re.fullmatch("[a-z]+", row["target"]) or
                    not isinstance(row["text"], str) or
                    not re.fullmatch(r"[A-Z][a-z]*(?: [a-z]+){4,8}[.?]", row["text"])):
                raise ValueError("Invalid feedback sentence")
            targets.append(row["target"])
            prompts.append(dict(index=len(prompts), set=group, text=row["text"], names=list(NAMES)))
    if len(set(targets)) != len(targets):
        raise ValueError("Repeated feedback target")
    for prompt, target in zip(prompts, targets, strict=True):
        text = prompt["text"]
        words = text[:-1].lower().split()
        if [w for w in words if w in targets] != [target]:
            raise ValueError("Expected exactly one target in its sentence")
        if prompt["set"] == "p":
            if not target.startswith("p"):
                raise ValueError("Expected a target spelled with initial p")
            # Change just the target initial, retaining case, punctuation and the
            # entire carrier. The alternative spellings can include nonwords.
            i = sum(len(w) + 1 for w in words[:words.index(target)])
            initials = vot.STOPS.upper() if i == 0 else vot.STOPS
            prompt["alternatives"] = [text[:i] + c + text[i+1:] for c in initials]
    return prompts, targets


def sentences():
    return _panel()[0]


def _diagnostic(rows, targets):
    # Only the original /p/ utterance is synthesized. A spelling preference
    # can affect this margin, so keep it separate from open recognition.
    margins, values, paired = {}, {}, {}
    for name in NAMES:
        scores = [vot._score(dict(row, stop="p"), name, [s + target[1:] for s in vot.STOPS])
                  for row, target in zip(rows, targets, strict=True) if row["set"] == "p"]
        margins[name] = m = [r["margin"] for r in scores]
        values[name] = dict(choices=sum(x > 0 for x in m), choiceTies=m.count(0),
                            confusion=dict(Counter(r["forced"] for r in scores)), medianMargin=median(m))
        if name != NAMES[0]:
            changes = [a - b for a, b in zip(margins[NAMES[0]], m, strict=True)]
            paired[name] = dict(margin=dict(median=median(changes), improved=sum(x > 0 for x in changes),
                                            tied=changes.count(0), regressed=sum(x < 0 for x in changes)))
    return dict(sentences=GROUPS["p"], order=list(vot.STOPS), values=values, paired=paired)


def _block(data, words, hits, strata):
    result = phase.block(data, words, strata)
    ids = [i for group in strata for i in group]
    n = result["targets"] = len(ids)
    # Repeat the paired draws in phase.block, using target counts as the
    # denominator. Positive changes here mean more exact hits for fb1.
    rng = random.Random(phase.SEED)
    draws = [[i for group in strata for i in rng.choices(group, k=len(group))] for _ in range(phase.DRAWS)]
    for name, value in result["values"].items():
        counts = {e: sum(v[i] for i in ids) for e, v in hits[name].items()}
        value["targetHits"] = counts
        value["targetMisses"] = {e: n - x for e, x in counts.items()}
        if name == NAMES[0]:
            continue
        paired = result["paired"][name]["targetHits"] = {}
        for e, values in hits[name].items():
            diff = [a - b for a, b in zip(hits[NAMES[0]][e], values, strict=True)]
            delta = [diff[i] for i in ids]
            ci = quantiles([sum(diff[i] for i in sample) / n for sample in draws], n=40, method="inclusive")
            paired[e] = dict(delta=sum(delta) / n, ci95=[ci[0], ci[-1]], improved=delta.count(1),
                             tied=delta.count(0), regressed=delta.count(-1))
    return result


def summarize(report):
    if report.get("winner") != NAMES[0]:
        raise ValueError("Expected the fixed feedback comparison")
    prompts, targets = _panel()
    rows = report.get("rows")
    vot._validate(rows, prompts, "quality", NAMES)
    words = []
    data = {n: {k: [] for k in ("utmos", *phase.ENGINES)} for n in NAMES}
    hits = {n: {e: [] for e in phase.ENGINES} for n in NAMES}
    for row, target in zip(rows, targets, strict=True):
        if row["set"] == "p":
            if not isinstance(row.get("losses"), dict) or set(row["losses"]) != set(NAMES):
                raise ValueError("Incomplete four-way CTC evidence")
        elif "losses" in row or "alternatives" in row:
            raise ValueError("Unexpected CTC alternatives for a control")
        ref = row["text"][:-1].lower().split()
        words.append(len(ref))
        for name, metrics in data.items():
            quality = row["quality"][name]
            score = quality.get("utmos") if isinstance(quality, dict) else None
            if type(score) not in (int, float) or not 1 <= score <= 5:
                raise ValueError("Invalid UTMOS")
            metrics["utmos"].append(score)
            for engine in phase.ENGINES:
                actual = row["heard"][name][engine].lower().split()
                metrics[engine].append(distance(ref, actual))
                hits[name][engine].append(target in actual)
    strata = [[i for i, row in enumerate(rows) if row["set"] == g] for g in GROUPS]
    return dict(winner=NAMES[0], seed=phase.SEED, draws=phase.DRAWS, diagnostic=_diagnostic(rows, targets),
                combined=_block(data, words, hits, strata),
                **{g: _block(data, words, hits, [ids]) for g, ids in zip(GROUPS, strata, strict=True)})
