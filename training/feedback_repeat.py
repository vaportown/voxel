"""Compare two utterances of each held-out /p/ word using open transcripts."""
import json
from pathlib import Path
import random
import re
from statistics import quantiles

if __package__:
    from . import phase_audit as phase, vot_audit as vot
    from .recognize import distance
else:
    import phase_audit as phase
    import vot_audit as vot
    from recognize import distance


NAMES = ("fb2", "fb1", "sm2", "teacher")
CONTEXTS = ("neutral", "conversation")
COUNT = 32


def _panel():
    items = json.loads(Path(__file__).with_name("feedback-repeat.json").read_bytes())
    if not isinstance(items, list) or len(items) != COUNT:
        raise ValueError("Expected 32 paired targets")
    prompts, targets = [], []
    for item in items:
        if (not isinstance(item, dict) or item.keys() != {"target", *CONTEXTS} or
                not isinstance(item["target"], str) or not re.fullmatch("p[a-z]+", item["target"])):
            raise ValueError("Expected one /p/ word and both contexts")
        targets.append(item["target"])
        for group in CONTEXTS:
            text = item[group]
            if (not isinstance(text, str) or not re.fullmatch(r"[A-Z][a-z]*(?: [a-z]+){3,8}[.?]", text)
                    or (len(text.split()) == 4) != (group == "neutral")):
                raise ValueError("Invalid confirmation sentence")
            prompts.append(dict(index=len(prompts), set=group, text=text, names=list(NAMES)))
    if len(set(targets)) != COUNT:
        raise ValueError("Repeated confirmation target")
    for i, row in enumerate(prompts):
        if [w for w in row["text"][:-1].lower().split() if w in targets] != [targets[i//2]]:
            raise ValueError("Expected only the scheduled target")
    return prompts, targets


def sentences():
    return _panel()[0]


def _paired(diff, denominator, draws):
    estimates = [sum(diff[i] for i in sample) / denominator for sample in draws]
    ci = quantiles(estimates, n=40, method="inclusive")
    return dict(delta=sum(diff)/denominator, ci95=[ci[0], ci[-1]], improved=sum(x > 0 for x in diff),
                tied=diff.count(0), regressed=sum(x < 0 for x in diff))


def _block(rows, targets, contexts):
    # Give phase.block one entry per target. Sum edit counts and reference
    # lengths before division, and average quality across its two recordings.
    size = len(contexts)
    words = []
    data = {n: {k: [] for k in ("utmos", *phase.ENGINES)} for n in NAMES}
    hits = {n: {e: [] for e in phase.ENGINES} for n in NAMES}
    for i, target in enumerate(targets):
        pair = [rows[2*i + j] for j in contexts]
        refs = [r["text"][:-1].lower().split() for r in pair]
        words.append(sum(map(len, refs)))
        for name, metrics in data.items():
            metrics["utmos"].append(sum(r["quality"][name]["utmos"] for r in pair) / size)
            for engine in phase.ENGINES:
                actual = [r["heard"][name][engine].lower().split() for r in pair]
                metrics[engine].append(sum(distance(a, b) for a, b in zip(refs, actual, strict=True)))
                hits[name][engine].append(sum(target in text for text in actual))

    ids = range(len(targets))
    result = phase.block(data, words, [ids])
    n = size * len(targets)
    result.update(sentences=n, targets=n, uniqueTargets=len(targets))
    # Repeat exactly the word draws used above for each recognition measure.
    rng = random.Random(phase.SEED)
    draws = [rng.choices(ids, k=len(ids)) for _ in range(phase.DRAWS)]
    for name, value in result["values"].items():
        value["targetMisses"] = {e: n - sum(v) for e, v in hits[name].items()}
        for engine in phase.ENGINES:
            a, b = hits[NAMES[0]][engine], hits[name][engine]
            value.setdefault("targetHits", {})[engine] = sum(b)
            if size == 2:
                value.setdefault("bothHits", {})[engine] = b.count(2)
            if name == NAMES[0]:
                continue
            paired = result["paired"][name]
            diff = [x - y for x, y in zip(a, b, strict=True)]
            paired.setdefault("targetHits", {})[engine] = _paired(diff, n, draws)
            if size == 2:
                diff = [(x == 2) - (y == 2) for x, y in zip(a, b, strict=True)]
                paired.setdefault("bothHits", {})[engine] = _paired(diff, len(ids), draws)
    return result


def summarize(report):
    if report.get("winner") != NAMES[0]:
        raise ValueError("Expected the fixed half-strength filter")
    prompts, targets = _panel()
    rows = report.get("rows")
    vot._validate(rows, prompts, "quality", NAMES)
    for row in rows:
        if any(key in row for key in ("alternatives", "losses", "target")):
            raise ValueError("Expected open transcription only")
        for quality in row["quality"].values():
            score = quality.get("utmos") if isinstance(quality, dict) else None
            if type(score) not in (float, int) or not 1 <= score <= 5:
                raise ValueError("Invalid UTMOS")
    return dict(winner=NAMES[0], comparison="sm2", primary="whisper", seed=phase.SEED, draws=phase.DRAWS,
                combined=_block(rows, targets, (0, 1)),
                **{group: _block(rows, targets, (i,)) for i, group in enumerate(CONTEXTS)})
