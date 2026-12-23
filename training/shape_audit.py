"""Score the locked voice and its controls on two new groups of prompts."""
import json
from pathlib import Path
import re

if __package__:
    from . import phase_audit as phase
    from .recognize import distance
else:
    import phase_audit as phase
    from recognize import distance

CONTROLS = ("m4", "n5", "teacher")


def manifest(holdback=False):
    source = "shape-holdback.json" if holdback else "shape-lines.json"
    groups = json.loads(Path(__file__).with_name(source).read_bytes())
    if (not isinstance(groups, dict) or set(groups) != set(phase.SETS)
            or any(not isinstance(g, list) or len(g) != 24 for g in groups.values())):
        raise ValueError("Expected two groups of 24 prompts")
    cases = [(k, text) for k in phase.SETS for text in groups[k]]
    for _, text in cases:
        if not isinstance(text, str) or not re.fullmatch(r"[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]", text):
            raise ValueError("Expected a five to nine word prompt")
    if len({text[:-1].lower() for _, text in cases}) != 48:
        raise ValueError("Repeated confirmation prompt")
    if holdback:
        def triples(rows):
            sequences = [s[:-1].lower().split() for _, s in rows]
            return {tuple(w[i:i+3]) for w in sequences for i in range(len(w)-2)}
        if triples(cases) & triples(manifest() + phase.manifest()):
            raise ValueError("Repeated phrase from a previous panel")
    return cases


def controls(holdback):
    return ("m4", "k4", "teacher") if holdback else CONTROLS


def summarize(report, holdback=False):
    """Use the same sentence draws and signed teacher gaps as the phase study."""
    if not isinstance(report, dict):
        raise ValueError("Expected a confirmation report")
    winner, rows = report.get("winner"), report.get("rows")
    if (not isinstance(winner, str) or not re.fullmatch(r"[A-Za-z0-9]{2,4}", winner)
            or winner in controls(holdback)):
        raise ValueError("Invalid or reserved candidate ID")
    if not isinstance(rows, list) or len(rows) != 48:
        raise ValueError("Expected 48 confirmation rows")

    data = {n: {k: [] for k in ("utmos", *phase.ENGINES)} for n in (winner, *controls(holdback))}
    words = []
    for i, (group, text) in enumerate(manifest(holdback)):
        r = rows[i]
        if (not isinstance(r, dict) or type(r.get("index")) is not int or r["index"] != i
                or r.get("text") != text or r.get("set") != group):
            raise ValueError(f"Unexpected prompt or order at row {i}")
        for field in ("heard", "quality"):
            if not isinstance(r.get(field), dict) or r[field].keys() != data.keys():
                raise ValueError(f"Unexpected voices in {field} at row {i}")
        ref = text[:-1].lower().split()
        words.append(len(ref))
        for name, metrics in data.items():
            quality, heard = r["quality"][name], r["heard"][name]
            score = quality.get("utmos") if isinstance(quality, dict) else None
            if type(score) not in (float, int) or not 1 <= score <= 5:
                raise ValueError(f"Invalid UTMOS for {name} at row {i}")
            if (not isinstance(heard, dict) or set(heard) != set(phase.ENGINES)
                    or not all(isinstance(s, str) for s in heard.values())):
                raise ValueError(f"Invalid transcripts for {name} at row {i}")
            metrics["utmos"].append(score)
            for engine in phase.ENGINES:
                metrics[engine].append(distance(ref, heard[engine].lower().split()))

    strata = [range(24), range(24, 48)]
    return dict(winner=winner, seed=phase.SEED, draws=phase.DRAWS,
                combined=phase.block(data, words, strata),
                **{k: phase.block(data, words, [s]) for k, s in zip(phase.SETS, strata, strict=True)})
