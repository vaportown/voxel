"""Compare the two possible assignments of a word pair to two spoken sentences."""

import json
import math
from pathlib import Path
import random
import re
from statistics import quantiles

GROUPS = ("onsetStops", "codaStops", "onsetFricatives", "codaFricatives")
ENGINES = ("ctc", "whisper")
SEED, DRAWS = 421, 2000


def cases(names):
    return paired_cases(names, Path(__file__).with_suffix(".json"), GROUPS)


def paired_cases(names, path, groups, *, repeat_targets=False):
    """Consecutive rows swap a single target while keeping its context fixed."""
    panel = json.loads(path.read_bytes())
    frames, pairs = panel["frames"], panel["pairs"]
    if (tuple(pairs) != groups or len(frames) != 8 or len(set(frames)) != 8
            or any(not re.fullmatch(r"[A-Z][a-z]*(?: (?:[a-z]+|_))+[.?]", f)
                   or f.count("_") != 1 for f in frames)):
        raise ValueError("Expected eight contexts with one target slot")
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct voices")
    rows, targets = [], set()
    for group, items in pairs.items():
        if len(items) != len(frames):
            raise ValueError("Expected one pair per context")
        for frame, words in zip(frames, items, strict=True):
            if len(words) != 2 or words[0] == words[1]:
                raise ValueError("Expected two different words")
            for target in words:
                if not re.fullmatch("[a-z]+", target) or (not repeat_targets and target in targets):
                    raise ValueError("Expected distinct target words")
                targets.add(target)
            a, b = words
            for target, other in ((a, b), (b, a)):
                rows.append(dict(text=frame.replace("_", target), foil=frame.replace("_", other),
                                 set="listening", group=group, pair=len(rows) // 2, index=len(rows),
                                 target=target, names=list(names)))
    return rows


def measure(row, name):
    """Return the target's CTC advantage over its foil and exact open transcript hits."""
    # Losses refer to the same audio under each full sentence spelling.
    losses = row["losses"][name]
    heard = row["heard"][name]
    if (not isinstance(losses, (tuple, list)) or len(losses) != 2
            or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in losses)):
        raise ValueError("Expected finite CTC costs for both spellings")
    if (not isinstance(heard, dict) or set(heard) != set(ENGINES)
            or not all(isinstance(t, str) for t in heard.values())):
        raise ValueError("Expected both open transcripts")
    hits = {e: row["target"] in heard[e].lower().split() for e in ENGINES}
    return losses[1] - losses[0], hits


def _pair(first, second, name):
    a, left = measure(first, name)
    b, right = measure(second, name)
    # A fixed spelling preference adds opposite offsets to a and b.
    # If swapping both labels costs more, the assignment is correct.
    return dict(matched=int(a + b > 0), ties=int(a + b == 0),
                choices=int(a > 0) + int(b > 0), choiceTies=int(a == 0) + int(b == 0),
                both=int(a > 0 and b > 0), **{e: left[e] + right[e] for e in ENGINES})


def _block(observations, names, strata):
    ids = [i for group in strata for i in group]
    count = len(ids)
    rng = random.Random(SEED)
    # Keep each two-way assignment intact and use the same draws across voices.
    draws = [[i for group in strata for i in rng.choices(group, k=len(group))]
             for _ in range(DRAWS)]
    values, paired = {}, {}
    challenger = names[0]
    for name in names:
        entries = observations[name]
        totals = {key: sum(entries[i][key] for i in ids) for key in entries[0]}
        # Treat ties as half successes for chance calibration. Keep strict
        # counts separately so a collapsed contrast cannot hide behind 50%.
        rates = dict(assignment=[r["matched"] + .5 * r["ties"] for r in entries],
                     choice=[(r["choices"] + .5 * r["choiceTies"]) / 2 for r in entries],
                     **{e: [r[e] / 2 for r in entries] for e in ENGINES})
        values[name] = dict(matched=totals["matched"], ties=totals["ties"], both=totals["both"],
                            choices=totals["choices"], choiceTies=totals["choiceTies"],
                            hits={e: totals[e] for e in ENGINES},
                            rates={k: sum(v[i] for i in ids) / count for k, v in rates.items()})
        if name == challenger:
            reference = rates
            continue
        paired[name] = {}
        for key, scores in rates.items():
            diff = [a - b for a, b in zip(reference[key], scores, strict=True)]
            estimates = [sum(diff[i] for i in sample) / count for sample in draws]
            ci = quantiles(estimates, n=40, method="inclusive")
            paired[name][key] = dict(delta=sum(diff[i] for i in ids) / count, ci95=[ci[0], ci[-1]],
                                     improved=sum(diff[i] > 0 for i in ids),
                                     regressed=sum(diff[i] < 0 for i in ids))
    return dict(pairs=count, sentences=2 * count, values=values, paired=paired)


def validate_rows(rows, names, planned):
    if len(rows) != len(planned):
        raise ValueError(f"Expected both directions of all {len(planned) // 2} word pairs")
    for row, case in zip(rows, planned, strict=True):
        if (type(row.get("index")) is not int or type(row.get("pair")) is not int
                or any(row.get(k) != v for k, v in case.items() if k != "names")):
            raise ValueError("Unexpected pair, spelling, or order")
        for field in ("heard", "losses"):
            if not isinstance(row.get(field), dict) or set(row[field]) != set(names):
                raise ValueError("Incomplete voices for " + field)


def summarize(rows, names):
    """Positive paired deltas favor the first voice. Units are accuracy fractions."""
    return summarize_panel(rows, names, cases(names), GROUPS)


def summarize_panel(rows, names, planned, groups):
    """Resample complete pairs within the groups of a fixed panel."""
    validate_rows(rows, names, planned)
    observations = {n: [_pair(a, b, n) for a, b in zip(rows[::2], rows[1::2], strict=True)] for n in names}
    strata = [[r["pair"] for r in rows[::2] if r["group"] == group] for group in groups]
    return dict(challenger=names[0], seed=SEED, draws=DRAWS, combined=_block(observations, names, strata),
                **{g: _block(observations, names, [s]) for g, s in zip(groups, strata, strict=True)})
