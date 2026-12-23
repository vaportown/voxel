"""Audit native-timing stop onsets with open transcripts and four-way CTC choices."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import re
from statistics import median

if __package__:
    from . import phase_audit as phase
    from .recognize import distance
else:
    import phase_audit as phase
    from recognize import distance


NAMES = ("vt1", "vt0", "vt2", "sm2", "teacher")
LATER = ("lt1", "lt0", "lt2", "sm2", "teacher")
GROUPS = dict(p=16, t=8, k=8, control=16)
STOPS = "ptkg"
MODEL = "3d174d30c12f36f0a4b95efa91e7c7919ed786ba9413296e61ff2f56ee0eb5a9"
RUN = "51398826995"
COMMIT = "6e4e9170036e8a434747f9a17dcc47fc571bbe61"


def verify():
    folder = Path(__file__).parent
    report = json.loads((folder / "vot-report.json").read_bytes())
    if (sha256((folder / "vot-model.json").read_bytes()).hexdigest() != MODEL or
            report["sha256"] != MODEL or report["run"] != RUN or report["commit"] != COMMIT or
            report["tokens"] != 135 or report["validation"]["tokens"] != 45):
        raise ValueError("Unexpected VOT model or training report")
    return MODEL


def _panel(later=False):
    sizes = {"p": 24} if later else GROUPS
    groups = ({"p": json.loads(Path(__file__).with_name("vot-later.json").read_bytes())}
              if later else json.loads(Path(__file__).with_name("vot-lines.json").read_bytes()))
    if (not isinstance(groups, dict) or tuple(groups) != tuple(sizes) or
            any(not isinstance(groups[g], list) or len(groups[g]) != n for g, n in sizes.items())):
        raise ValueError("Unexpected VOT sentence groups")
    prompts, targets = [], []
    for group, items in groups.items():
        for item in items:
            if (not isinstance(item, dict) or item.keys() != {"target", "text"} or
                    not isinstance(item["target"], str) or not re.fullmatch("[a-z]+", item["target"]) or
                    not isinstance(item["text"], str) or
                    not re.fullmatch(r"[A-Z][a-z]*(?: [a-z]+){4,8}[.?]", item["text"])):
                raise ValueError("Invalid VOT prompt")
            targets.append(item["target"])
            prompts.append(dict(index=len(prompts), text=item["text"], set=group, names=list(LATER if later else NAMES)))
    if len(set(targets)) != len(targets):
        raise ValueError("Repeated target word")
    for prompt, target in zip(prompts, targets, strict=True):
        if [w for w in prompt["text"][:-1].lower().split() if w in targets] != [target]:
            raise ValueError("Expected one matching target")
    return prompts, targets


def sentences(later=False):
    return _panel(later)[0]


def _validate(rows, planned, field, names=NAMES):
    if not isinstance(rows, list) or len(rows) != len(planned):
        raise ValueError("Incomplete VOT panel")
    for row, case in zip(rows, planned, strict=True):
        if (not isinstance(row, dict) or type(row.get("index")) is not int or
                ("group" in case and type(row.get("group")) is not int) or
                any(row.get(k) != v for k, v in case.items() if k != "names") or
                any(k in row for k in ("input", "clock", "foil"))):
            raise ValueError("Unexpected VOT prompt, timing, or order")
        for key in ("heard", field):
            if not isinstance(row.get(key), dict) or set(row[key]) != set(names):
                raise ValueError("Missing VOT voice")
        for heard in row["heard"].values():
            if (not isinstance(heard, dict) or set(heard) != set(phase.ENGINES) or
                    not all(isinstance(s, str) for s in heard.values())):
                raise ValueError("Expected both open transcripts")


def summarize(report, later=False):
    names = LATER if later else NAMES
    if report.get("winner") != names[0]:
        raise ValueError("Expected the fixed VOT comparison")
    prompts, targets = _panel(later)
    rows = report.get("rows")
    _validate(rows, prompts, "quality", names)
    words = []
    data = {n: {k: [] for k in ("utmos", *phase.ENGINES)} for n in names}
    misses = {n: {e: [] for e in phase.ENGINES} for n in names}
    for row, target in zip(rows, targets, strict=True):
        ref = row["text"][:-1].lower().split()
        words.append(len(ref))
        for name, metrics in data.items():
            quality = row["quality"][name]
            score = quality.get("utmos") if isinstance(quality, dict) else None
            if type(score) not in (float, int) or not 1 <= score <= 5:
                raise ValueError("Invalid UTMOS")
            metrics["utmos"].append(score)
            for engine in phase.ENGINES:
                actual = row["heard"][name][engine].lower().split()
                metrics[engine].append(distance(ref, actual))
                misses[name][engine].append(target not in actual)

    def block(strata):
        result = phase.block(data, words, strata)
        ids = [i for group in strata for i in group]
        result["targets"] = len(ids)
        for name, value in result["values"].items():
            value["targetMisses"] = {e: sum(values[i] for i in ids) for e, values in misses[name].items()}
        return result

    if later:
        return dict(winner=names[0], seed=phase.SEED, draws=phase.DRAWS,
                    combined=block([list(range(len(rows)))]))
    # Preserve the 16/8/8 stop mix in each paired draw, including the treated-only summary.
    strata = [[i for i, r in enumerate(rows) if r["set"] == group] for group in GROUPS]
    return dict(winner=NAMES[0], seed=phase.SEED, draws=phase.DRAWS,
                combined=block(strata), treated=block(strata[:-1]),
                **{g: block([s]) for g, s in zip(GROUPS, strata, strict=True)})


def choices():
    items = json.loads(Path(__file__).with_name("vot-choices.json").read_bytes())
    if not isinstance(items, list) or len(items) != 6:
        raise ValueError("Expected six VOT quartets")
    rows, frames, targets = [], set(), set()
    for i, item in enumerate(items):
        if not isinstance(item, dict) or item.keys() != {"frame", "words"}:
            raise ValueError("Expected a frame and four words")
        frame, words = item["frame"], item["words"]
        if (not isinstance(frame, str) or not re.fullmatch(r"[A-Z][a-z]*(?: [a-z]+)* _(?: [a-z]+)*[.?]", frame)
                or frame.count("_") != 1 or frame in frames or not isinstance(words, list)
                or len(words) != 4 or any(not isinstance(w, str) or not re.fullmatch("[a-z]+", w) for w in words)):
            raise ValueError("Invalid word choice frame")
        frames.add(frame)
        texts = [frame.replace("_", w) for w in words]
        for stop, word, text in zip(STOPS, words, texts, strict=True):
            if word in targets or word in frame[:-1].lower().split():
                raise ValueError("Repeated choice target")
            targets.add(word)
            rows.append(dict(index=len(rows), group=i, set="listening", stop=stop, target=word,
                             text=text, alternatives=texts.copy(), names=list(NAMES)))
    return rows


def _score(row, name, targets):
    costs = row["losses"][name]
    if (not isinstance(costs, list) or len(costs) != len(STOPS) or
            any(type(c) not in (float, int) or not math.isfinite(c) or c < 0 for c in costs)):
        raise ValueError("Expected four finite CTC costs")
    index = STOPS.index(row["stop"])
    margin = min(c for i, c in enumerate(costs) if i != index) - costs[index]
    best = min(costs)
    forced = STOPS[costs.index(best)] if costs.count(best) == 1 else "tie"
    hits, decoded = {}, {}
    for engine, text in row["heard"][name].items():
        tokens = text.lower().split()
        found = [s for s, w in zip(STOPS, targets, strict=True) if w in tokens]
        hits[engine] = row["stop"] in found
        decoded[engine] = found[0] if len(found) == 1 else "multiple" if found else "other"
    return dict(margin=margin, forced=forced, hits=hits, decoded=decoded)


def _assignment(rows, name):
    # Each possible assignment uses each spelling once, cancelling a fixed spelling bias.
    costs = [r["losses"][name] for r in rows]
    totals = [math.fsum(c[i] for c, i in zip(costs, order, strict=True)) for order in permutations(range(4))]
    return min(totals[1:]) - totals[0]


def contrasts(rows):
    _validate(rows, choices(), "losses")
    quartets = [rows[i:i+4] for i in range(0, len(rows), 4)]
    data = {name: [_score(row, name, [r["target"] for r in group]) for group in quartets for row in group]
            for name in NAMES}

    def block(stops):
        ids = [i for i, r in enumerate(rows) if r["stop"] in stops]
        values, paired = {}, {}
        for name, scores in data.items():
            subset = [scores[i] for i in ids]
            values[name] = dict(
                choices=sum(s["margin"] > 0 for s in subset),
                choiceTies=sum(s["margin"] == 0 for s in subset),
                confusion=dict(Counter(s["forced"] for s in subset)),
                hits={e: sum(s["hits"][e] for s in subset) for e in phase.ENGINES},
                openConfusion={e: dict(Counter(s["decoded"][e] for s in subset)) for e in phase.ENGINES},
                medianMargin=median(s["margin"] for s in subset))
            if name != NAMES[0]:
                changes = [data[NAMES[0]][i]["margin"] - scores[i]["margin"] for i in ids]
                paired[name] = dict(margin=dict(median=median(changes), improved=sum(x > 0 for x in changes),
                                                regressed=sum(x < 0 for x in changes)))
        return dict(sentences=len(ids), values=values, paired=paired)

    combined = block(STOPS)
    combined["quartets"] = len(quartets)
    for name, value in combined["values"].items():
        margins = [_assignment(group, name) for group in quartets]
        value.update(matched=sum(x > 0 for x in margins), ties=margins.count(0))
    return dict(challenger=NAMES[0], combined=combined, treated=block("ptk"), **{s: block(s) for s in STOPS})
