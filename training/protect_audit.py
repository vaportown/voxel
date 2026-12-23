"""Pool the two frozen consonant panels without losing the paired observations."""
import json
import math
from pathlib import Path
import random
from statistics import quantiles
import sys

from . import consonant_audit, field_audit, phase_audit as phase, protect, release_error


def paired(numerators, denominators):
    """Resample whole sentences within 24-row strata. Compare against vc1."""
    n = len(denominators)
    if (not n or n % 24 or any(type(x) is not int or x < 0 for x in denominators)
            or not sum(denominators)):
        raise ValueError("Expected complete groups with positive total counts")
    rng = random.Random(phase.SEED)
    groups = [range(i, i+24) for i in range(0, n, 24)]
    draws = []
    for _ in range(phase.DRAWS):
        indices = [i for group in groups for i in rng.choices(group, k=24)]
        size = sum(denominators[i] for i in indices)
        if not size:
            raise ValueError("No events in resampled sentences")
        draws.append((indices, size))
    result = {}
    for name, series in numerators.items():
        if len(series) != n or not all(math.isfinite(x) and x >= 0 for x in series):
            raise ValueError("Incomplete or invalid observations")
        diff = [a-b for a,b in zip(series, numerators["vc1"], strict=True)]
        samples = [sum(diff[i] for i in sel)/size for sel, size in draws]
        ci = quantiles(samples, n=40, method="inclusive")
        result[name] = dict(delta=sum(diff)/sum(denominators), ci95=[ci[0],ci[-1]])
    return result


def acoustic(rows):
    names = ("vc1", *protect.MODES)
    result = {name: {} for name in names}
    for kind in release_error.KINDS:
        groups = {n: [r["audio"][n]["cue"][kind] for r in rows] for n in names}
        counts = [g["count"] for g in groups["vc1"]]
        if any([g["count"] for g in series] != counts for series in groups.values()):
            raise ValueError("Consonant event count mismatch")
        energy = {n: [g["sumDb"] for g in series] for n,series in groups.items()}
        changes = paired(energy, counts)
        for n in names:
            result[n][kind] = dict(count=sum(counts), db=sum(energy[n])/sum(counts), **changes[n])
    return result


def lexical(rows, dictionary, engine):
    data = {n: [consonant_audit.measure(r["text"], r["heard"][n][engine], dictionary)
                for r in rows] for n in protect.NAMES}
    result = {n: dict(unknown=sum(v["unknown"] for v in series)) for n,series in data.items()}
    for label, value, count in (("consonants", "edits", "phones"), ("words", "normalized", "words")):
        sizes = [v[count] for v in data["vc1"]]
        edits = {n: [v[value] for v in series] for n,series in data.items()}
        changes = paired(edits, sizes)
        for n in data:
            result[n][label] = dict(edits=sum(edits[n]), count=sum(sizes), **changes[n])
    return result


def confirmation(first, second, dictionary_path):
    if (not first.get("run") or not first.get("commit") or not first.get("parents") or
            any(first.get(k) != second.get(k) for k in ("run","commit","parents"))):
        raise ValueError("Mixed evaluations")
    rows, prompts = [], []
    for report, lane in zip((first, second), protect.PANELS, strict=True):
        if report.get("selectionRun") != "fixed-protect" or report.get("winner") != "pr1":
            raise ValueError("Unexpected reconstruction model")
        if len(report["rows"]) != 48:
            raise ValueError("Incomplete speech panel")
        rows.extend(report["rows"])
        prompts.extend(protect.sentences(lane))
    if len({r["text"] for r in rows}) != 96:
        raise ValueError("Repeated sentence")
    result = field_audit.measure(dict(winner="pr1", rows=rows), protect.NAMES, prompts)
    combined = result["combined"]
    combined["cue"] = acoustic(rows)
    dictionary = consonant_audit.load(dictionary_path)
    combined["lexical"] = {e: lexical(rows, dictionary, e) for e in phase.ENGINES}
    seconds = sum(r["audio"]["vc1"]["seconds"] for r in rows)
    combined["timing"] = {}
    for n in ("vc1", *protect.MODES):
        trials = [r["audio"][n] for r in rows]
        for r, trial in zip(rows, trials, strict=True):
            ref = r["audio"]["vc1"]
            if (trial["seconds"] != ref["seconds"] or trial["seconds"] <= 0
                    or trial["vocoderMs"] != ref["vocoderMs"] or trial["correctionMs"] < 0
                    or not math.isclose(trial["ms"], ref["ms"] + trial["correctionMs"])):
                raise ValueError("Inconsistent shared decode")
        combined["timing"][n] = {metric: sum(t[metric] for t in trials)/seconds
                                  for metric in ("ms", "vocoderMs", "correctionMs")}
    return result


if __name__ == "__main__":
    _, first, second, dictionary = sys.argv
    print(json.dumps(confirmation(json.loads(Path(first).read_bytes()), json.loads(Path(second).read_bytes()),
                                  dictionary), indent=2, allow_nan=False))
