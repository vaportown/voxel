"""Lock one diction challenger from the retired prompts before measuring transfer."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import phase, phase_select, phone_select, shape, shape_select, tournament as t
else:
    import phase, phase_select, phone_select, shape, shape_select, tournament as t

RUN = "51363571346"
CONTROLS = ["m4", "rp2", "sm2"]
CHALLENGERS = ["wb0", "wb1", "wb2", "wb3", "vv0", "vv1", "vv2", "vv3", "wv0", "wv1"]


def decision(entries):
    """Return the diagnostic challenger and whether it met all three criteria."""
    if [r["id"] for r in entries] != CONTROLS + CHALLENGERS:
        raise ValueError("Expected three controls and ten diction candidates in order")
    baseline = entries[len(CONTROLS) - 1]
    candidates = entries[len(CONTROLS):]
    for r in entries:
        edits = r["edits"]
        if (edits.keys() != t.bench.ENGINES.keys()
                or any(type(n) is not int or n < 0 for n in edits.values())
                or r["raw"] != sum(edits.values()) or not 0 <= r["bounded"] <= r["raw"]
                or r["words"] != baseline["words"] or r["words"] <= 0
                or type(r["utmos"]) not in (int, float) or not 1 <= r["utmos"] <= 5):
            raise ValueError("Inconsistent diction measurements")
    eligible = [r for r in candidates if r["raw"] < baseline["raw"]
                and all(r["edits"][e] <= baseline["edits"][e] for e in t.bench.ENGINES)
                and r["utmos"] >= baseline["utmos"] - .03]
    # The fallback still uses one diagnostic slot. It never changes the default.
    return phase_select.decision(eligible or candidates), bool(eligible)


def _choice(entries, configs, pins, folder):
    winner, qualified = decision(entries)
    broad = sha256((folder / "broad-net.json").read_bytes()).hexdigest()
    if broad != phone_select.BROAD:
        raise ValueError("Wrong second envelope predictor")
    return dict(winner=winner, qualified=qualified, comparison="sm2", run=RUN,
                sha256={**pins, "broad-net": broad}, settings=configs[winner],
                vowelMap=sha256((t.HERE / "word-vowels.json").read_bytes()).hexdigest(),
                development=entries)


def select(folder):
    data = t.load(folder, "diction")
    configs, cases = shape.development_cases("diction")
    pins = t.load(t.HERE, "shape-shortlist")["sha256"]
    if (data["run"] != RUN or data["parents"] != phase.PARENTS or data["models"] != pins
            or data["configs"] != configs):
        raise ValueError("Unexpected diction experiment")
    names = cases[0]["names"]
    rows = data["rows"]
    for split in (0, 1):
        ids = {r["index"] for r in shape.prompts(names, split)}
        shape_select.check([r for r in rows if r["index"] in ids], names, split)
    entries = shape.ranking(rows, names)
    if entries != data["candidates"] or [r["index"] for r in rows] != list(range(48)):
        raise ValueError("Unexpected development ranking or order")
    for entry in entries:
        name = entry["id"]
        entry["edits"] = {}
        for engine in t.bench.ENGINES:
            count = sum(t.bench.recognize.distance(r["text"][:-1].lower().split(),
                                                   r["heard"][name][engine].split()) for r in rows)
            if count != data["scores"][name][engine]["word_edits"]:
                raise ValueError("Unexpected recognizer edit count")
            entry["edits"][engine] = count
    return _choice(entries, configs, pins, folder)


def verify(work, pins):
    choice = t.load(t.HERE, "word-choice")
    configs, _ = shape.development_cases("diction")
    expected = _choice(choice["development"], configs, pins, work / "out")
    if choice != expected or choice["qualified"] is not expected["qualified"]:
        raise ValueError("Mismatched diction comparison")
    t.bench.save(work / "out/locked.json", choice)
    return choice["winner"], choice["comparison"]


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1])), allow_nan=False, indent=2))
