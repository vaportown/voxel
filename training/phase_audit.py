"""Audit paired speech scores on the two fixed sets of fresh prompts."""
import json
import math
from pathlib import Path
import random
import re
from statistics import quantiles

if __package__:
    from .recognize import distance
else:
    from recognize import distance

SEED, DRAWS = 421, 2000
ENGINES = ("ctc", "whisper")
CONTROLS = ("d2", "incumbent", "teacher")
SETS = ("ordinary", "difficult")


def manifest():
    groups = json.loads(Path(__file__).with_name("phase-lines.json").read_bytes())
    if set(groups) != set(SETS) or any(len(groups[k]) != 24 for k in SETS):
        raise ValueError("Expected two groups of 24 prompts")
    expected = [(k, text) for k in SETS for text in groups[k]]
    if len({text[:-1].lower() for _, text in expected}) != 48:
        raise ValueError("Repeated fresh prompt")
    return expected


def observations(report):
    if not isinstance(report, dict):
        raise ValueError("Expected a fresh report")
    winner, rows = report.get("winner"), report.get("rows")
    if not isinstance(winner, str) or not re.fullmatch(r"[ngchpfaim][0-5]|[gc][67]|b[0-9]|v[0-3]", winner):
        raise ValueError("Invalid candidate ID")
    if not isinstance(rows, list) or len(rows) != 48:
        raise ValueError("Expected 48 fresh rows")
    voices = [winner, *CONTROLS]
    if winner != "n5" and isinstance(rows[0], dict) and isinstance(rows[0].get("heard"), dict):
        if "n5" in rows[0]["heard"]:
            voices.append("n5")
    data = {n: {k: [] for k in ("utmos", *ENGINES)} for n in voices}
    words = []
    for i, (group, text) in enumerate(manifest()):
        r = rows[i]
        if (not isinstance(r, dict) or type(r.get("index")) is not int or r["index"] != i
                or r.get("text") != text or r.get("set") != group):
            raise ValueError(f"Unexpected prompt or order at row {i}")
        for field in ("heard", "quality"):
            if not isinstance(r.get(field), dict) or set(r[field]) != set(voices):
                raise ValueError(f"Unexpected voices in {field} at row {i}")
        ref = text[:-1].lower().split()
        words.append(len(ref))
        for n in voices:
            ratings, heard = r["quality"][n], r["heard"][n]
            score = ratings.get("utmos") if isinstance(ratings, dict) else None
            if type(score) not in (float, int) or not 1 <= score <= 5 or not math.isfinite(score):
                raise ValueError(f"Invalid UTMOS for {n} at row {i}")
            if (not isinstance(heard, dict) or set(heard) != set(ENGINES)
                    or not all(isinstance(s, str) for s in heard.values())):
                raise ValueError(f"Invalid transcripts for {n} at row {i}")
            data[n]["utmos"].append(score)
            for e in ENGINES:
                # A decoder can validly return an empty transcript.
                data[n][e].append(distance(ref, heard[e].lower().split()))
    return data, words


def block(data, words, strata):
    indices = [i for group in strata for i in group]
    length = len(indices)
    total = sum(words[i] for i in indices)
    rng = random.Random(SEED)
    draws = []
    for _ in range(DRAWS):
        # Both voices and all three metrics use the same sentence draws.
        sample = [i for group in strata for i in rng.choices(group, k=len(group))]
        draws.append((sample, sum(words[i] for i in sample)))
    values, paired = {}, {}
    winner = next(iter(data))
    for n, metrics in data.items():
        edits = {e: sum(metrics[e][i] for i in indices) for e in ENGINES}
        values[n] = dict(utmos=sum(metrics["utmos"][i] for i in indices) / length,
                         edits=edits, **{e: edits[e] / total for e in ENGINES})
        if n == winner:
            continue
        paired[n] = {}
        for k in metrics:
            quality = k == "utmos"
            diff = [a - b for a, b in zip(data[winner][k], metrics[k], strict=True)]
            estimates = [sum(diff[i] for i in sample) / (length if quality else size)
                         for sample, size in draws]
            ci = quantiles(estimates, n=40, method="inclusive")
            delta = sum(diff[i] for i in indices) / (length if quality else total)
            improved = sum((diff[i] > 0 if quality else diff[i] < 0) for i in indices)
            tied = sum(diff[i] == 0 for i in indices)
            paired[n][k] = dict(delta=delta, ci95=[ci[0], ci[-1]], improved=improved,
                                tied=tied, regressed=length - improved - tied)
    # Positive gaps mean the winner falls short of the teacher. These are
    # separate intervals on proxy scores, with no human preference data.
    gaps = {}
    for k, measurement in paired["teacher"].items():
        sign = -1 if k == "utmos" else 1
        gaps[k] = dict(gap=sign * measurement["delta"],
                       ci95=sorted(sign * bound for bound in measurement["ci95"]))
    return dict(sentences=length, words=total, values=values, paired=paired, teacherGap=gaps,
                atTeacherPointEstimates=all(m["gap"] <= 0 for m in gaps.values()),
                atTeacherUpperBounds=all(m["ci95"][1] <= 0 for m in gaps.values()))


def summarize(report):
    """Return winner minus each control in UTMOS points and WER fractions."""
    data, words = observations(report)
    strata = [range(24), range(24, 48)]
    return dict(winner=report["winner"], seed=SEED, draws=DRAWS,
                combined=block(data, words, strata),
                **{k: block(data, words, [s]) for k, s in zip(SETS, strata, strict=True)})
