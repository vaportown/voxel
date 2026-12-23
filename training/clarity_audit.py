"""Audit three fixed groups of fresh speech and count exact target-word misses."""
import json
from pathlib import Path
import re

if __package__:
    from . import phase_audit as phase
    from .recognize import distance
else:
    import phase_audit as phase
    from recognize import distance

CONTROLS = ("m4", "rp2", "teacher")
SETS = ("ordinary", "stops", "fricatives")
SIZE = 16


def _groups(name, keys):
    groups = json.loads(Path(__file__).with_name(name).read_bytes())
    if (not isinstance(groups, dict) or tuple(groups) != keys or
            any(not isinstance(lines, list) or len(lines) != SIZE for lines in groups.values())):
        raise ValueError(f"Unexpected groups or row counts in {name}")
    return groups


def _panel():
    groups = _groups("clarity-panel.json", SETS)
    targets = _groups("clarity-targets.json", SETS[1:])
    words = [word for group in targets.values() for word in group]
    if (any(not isinstance(w, str) or not re.fullmatch("[a-z]+", w) for w in words)
            or len(set(words)) != len(words)):
        raise ValueError("Expected distinct target words")
    prompts = [(k, text) for k in SETS for text in groups[k]]
    labels = [None] * SIZE + words
    seen = set()
    for (_, text), target in zip(prompts, labels, strict=True):
        if not isinstance(text, str) or not re.fullmatch(r"[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]", text):
            raise ValueError("Expected a five to nine word prompt")
        tokens = text[:-1].lower().split()
        if [word for word in tokens if word in words] != ([target] if target else []):
            raise ValueError("Target word does not match the prompt")
        for triple in zip(tokens, tokens[1:], tokens[2:]):
            if triple in seen:
                raise ValueError("Repeated phrase in clarity panel")
            seen.add(triple)
    return prompts, labels


def manifest():
    return _panel()[0]


def summarize(report):
    """Keep recognition errors and exact word retention as separate measurements."""
    prompts, labels = _panel()
    return summarize_panel(report, prompts, labels, SETS, CONTROLS)


def summarize_panel(report, prompts, labels, sets, controls):
    """Use the same paired draws and exact target rules on each 48-line panel."""
    if len(prompts) != len(labels) or len(prompts) != len(sets) * SIZE:
        raise ValueError("Incomplete panel")
    if not isinstance(report, dict):
        raise ValueError("Expected a clarity report")
    winner, rows = report.get("winner"), report.get("rows")
    if (not isinstance(winner, str) or not re.fullmatch(r"[A-Za-z0-9]{2,4}", winner)
            or winner in controls):
        raise ValueError("Invalid or reserved candidate ID")
    if not isinstance(rows, list) or len(rows) != len(prompts):
        raise ValueError("Expected 48 clarity rows")

    data = {n: {k: [] for k in ("utmos", *phase.ENGINES)} for n in (winner, *controls)}
    misses = {n: {e: [] for e in phase.ENGINES} for n in data}
    words = []
    for i, (group, text) in enumerate(prompts):
        row = rows[i]
        if (not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != i
                or row.get("text") != text or row.get("set") != group):
            raise ValueError(f"Unexpected prompt or order at row {i}")
        for field in ("heard", "quality"):
            if not isinstance(row.get(field), dict) or row[field].keys() != data.keys():
                raise ValueError(f"Unexpected voices in {field} at row {i}")
        ref = text[:-1].lower().split()
        words.append(len(ref))
        for name, metrics in data.items():
            quality, heard = row["quality"][name], row["heard"][name]
            score = quality.get("utmos") if isinstance(quality, dict) else None
            if type(score) not in (float, int) or not 1 <= score <= 5:
                raise ValueError(f"Invalid UTMOS for {name} at row {i}")
            if (not isinstance(heard, dict) or set(heard) != set(phase.ENGINES)
                    or not all(isinstance(s, str) for s in heard.values())):
                raise ValueError(f"Invalid transcripts for {name} at row {i}")
            metrics["utmos"].append(score)
            for engine in phase.ENGINES:
                actual = heard[engine].lower().split()
                metrics[engine].append(distance(ref, actual))
                misses[name][engine].append(labels[i] is not None and labels[i] not in actual)

    def block(strata):
        result = phase.block(data, words, strata)
        indices = [i for group in strata for i in group if labels[i] is not None]
        result["targets"] = len(indices)
        for name, value in result["values"].items():
            value["targetMisses"] = {e: sum(misses[name][e][i] for i in indices)
                                     for e in phase.ENGINES}
        return result

    strata = [range(i, i + SIZE) for i in range(0, len(rows), SIZE)]
    return dict(winner=winner, seed=phase.SEED, draws=phase.DRAWS, combined=block(strata),
                **{k: block([s]) for k, s in zip(sets, strata, strict=True)})
