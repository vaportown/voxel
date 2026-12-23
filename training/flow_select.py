"""Freeze one excitation candidate on the retired development texts."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import phase, phase_select, phone_select, shape, shape_select, tournament as t
else:
    import phase, phase_select, phone_select, shape, shape_select, tournament as t

RUN = "51369431538"
CONTROLS = ["m4", "sm2"]
CHALLENGERS = [f"{kind}{i}" for kind, count in (("fs", 4), ("tr", 4), ("lp", 3), ("ft", 3))
               for i in range(count)]


RUNS = {"flow": RUN, "cycle": "51372258562", "dispersion": "51375892841"}
NET = "dd2ef6facd737a54c98a74e19751f4c962fd914bf697445500b8458428b9ae06"
MEAN = "7adb463cc0d1731f0cc70e4ccc3606cf605468a9d5c9d39898415560532dbedd"
GRIDS = {"flow": CHALLENGERS, "cycle": [f"cy{i}" for i in range(12)],
         "dispersion": [f"pa{i}" for i in range(8)] + [f"pd{i}" for i in range(6)]}
REVISIONS = {"cycle": "83bf67f2ced34ca3068cc207fc7f26207426bb56",
             "dispersion": "25f80e4cafd46f9867f2a04eae9b4906bc3e8b1d"}


def decision(entries, family="flow"):
    if [r["id"] for r in entries] != CONTROLS + GRIDS[family]:
        raise ValueError("Expected the excitation controls and candidates in order")
    baseline = entries[1]
    for r in entries:
        edits = r["edits"]
        if (edits.keys() != t.bench.ENGINES.keys()
                or any(type(n) is not int or n < 0 for n in edits.values())
                or r["raw"] != sum(edits.values()) or not 0 <= r["bounded"] <= r["raw"]
                or r["words"] != baseline["words"] or r["words"] <= 0
                or type(r["utmos"]) not in (int, float) or not 1 <= r["utmos"] <= 5):
            raise ValueError("Inconsistent excitation measurements")
    # The constant periodicity control tests whether learning is necessary.
    challengers = [r for r in entries[2:] if r["id"] != "cy10"]
    eligible = [r for r in challengers
                if (r["raw"] < baseline["raw"] or r["utmos"] >= baseline["utmos"] + .03)
                and r["utmos"] >= baseline["utmos"] - .03
                and all(r["edits"][e] <= baseline["edits"][e] for e in t.bench.ENGINES)]
    # Reserve a single diagnostic comparison even if all candidates fail.
    return phase_select.decision(eligible or challengers), bool(eligible)


def _choice(entries, configs, pins, folder, family):
    winner, qualified = decision(entries, family)
    extra = {}
    if family in REVISIONS:
        for name, digest in (("cycle-net", NET), ("cycle-fit", MEAN)):
            if sha256((t.HERE / (name + ".json")).read_bytes()).hexdigest() != digest:
                raise ValueError("Wrong periodicity weights")
        extra = dict(periodicity=NET, trainingMean=MEAN)
    broad = sha256((folder / "broad-net.json").read_bytes()).hexdigest()
    if broad != phone_select.BROAD:
        raise ValueError("Wrong second envelope predictor")
    return dict(winner=winner, qualified=qualified, comparison="sm2", run=RUNS[family], **extra,
                sha256={**pins, "broad-net": broad}, settings=configs[winner], development=entries)


def select(folder, family="flow"):
    data = t.load(folder, family)
    configs, cases = shape.development_cases(family)
    pins = t.load(t.HERE, "shape-shortlist")["sha256"]
    if (data["run"] != RUNS[family] or data["parents"] != phase.PARENTS or data["models"] != pins
            or data["configs"] != configs):
        raise ValueError("Unexpected excitation experiment")
    if family in REVISIONS and data["commit"] != REVISIONS[family]:
        raise ValueError("Wrong periodicity development commit")
    rows = data["rows"]
    names = cases[0]["names"]
    if [r["index"] for r in rows] != [r["index"] for r in cases]:
        raise ValueError("Unexpected development order")
    for split in (0, 1):
        ids = {r["index"] for r in shape.prompts(names, split)}
        shape_select.check([r for r in rows if r["index"] in ids], names, split)
    entries = shape.ranking(rows, names)
    if entries != data["candidates"]:
        raise ValueError("Unexpected excitation ranking")
    for entry in entries:
        name = entry["id"]
        entry["edits"] = {}
        for engine in t.bench.ENGINES:
            count = sum(t.bench.recognize.distance(r["text"][:-1].lower().split(),
                                                   r["heard"][name][engine].split()) for r in rows)
            if count != data["scores"][name][engine]["word_edits"]:
                raise ValueError("Unexpected recognizer edit count")
            entry["edits"][engine] = count
    return _choice(entries, configs, pins, folder, family)


def verify(work, pins, family="flow"):
    choice = t.load(t.HERE, family + "-choice")
    configs, _ = shape.development_cases(family)
    expected = _choice(choice["development"], configs, pins, work / "out", family)
    if choice != expected or choice["qualified"] is not expected["qualified"]:
        raise ValueError("Mismatched excitation comparison")
    t.bench.save(work / "out/locked.json", choice)
    return choice["winner"], choice["comparison"]


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1]), *sys.argv[2:]), allow_nan=False, indent=2))
