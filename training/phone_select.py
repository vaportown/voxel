"""Freeze one experimental setting on the retired panel before any transfer tests."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import phase, phase_select, shape, shape_select, tournament as t
else:
    import phase, phase_select, shape, shape_select, tournament as t

RUN = "51356810069"
BROAD = "f0dc23bd6b0ff5582e80c9383b450d2659dca0a13a51c69c36ec04026e25c691"


def decision(entries):
    # Select one challenger even if the reference wins. A negative diagnostic
    # does not change the default or grant another try on the new text.
    names = [f"ph{i}" for i in range(5)] + [f"sm{i}" for i in range(4)]
    if [r["id"] for r in entries] != ["m4", "k4", "rp2", "uv2", *names]:
        raise ValueError("Expected all nine interventions and four controls")
    return phase_select.decision(entries[4:])


def select(folder):
    data = t.load(folder, "guide")
    configs, cases = shape.development_cases("guide")
    pins = t.load(t.HERE, "shape-shortlist")["sha256"]
    if (data["run"] != RUN or data["parents"] != phase.PARENTS or data["models"] != pins
            or data["configs"] != configs or sha256((folder / "broad-net.json").read_bytes()).hexdigest() != BROAD):
        raise ValueError("Unexpected guide experiment")
    names = cases[0]["names"]
    rows = data["rows"]
    for split in (0, 1):
        ids = {r["index"] for r in shape.prompts(names, split)}
        shape_select.check([r for r in rows if r["index"] in ids], names, split)
    entries = shape.ranking(rows, names)
    if entries != data["candidates"] or [r["index"] for r in rows] != list(range(48)):
        raise ValueError("Unexpected development ranking or order")
    winner = decision(entries)
    if winner.startswith("sm"):
        pins["broad-net"] = BROAD
    return dict(winner=winner, comparison="rp2", run=RUN, sha256=pins, settings=configs[winner],
                phoneMap=sha256((t.HERE / "phone-map.json").read_bytes()).hexdigest(), development=entries)


def verify(work, pins):
    choice = t.load(t.HERE, "phone-choice")
    winner = decision(choice["development"])
    configs, _ = shape.development_cases("guide")
    if winner.startswith("sm"):
        pins["broad-net"] = sha256((work / "out/broad-net.json").read_bytes()).hexdigest()
        if pins["broad-net"] != BROAD:
            raise ValueError("Wrong second envelope predictor")
    if (choice["winner"] != winner or choice["run"] != RUN or pins != choice["sha256"]
            or configs[winner] != choice["settings"] or choice["comparison"] != "rp2"
            or sha256((t.HERE / "phone-map.json").read_bytes()).hexdigest() != choice["phoneMap"]):
        raise ValueError("Mismatched phone comparison")
    t.bench.save(work / "out/locked.json", choice)
    return winner, choice["comparison"]


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1])), allow_nan=False, indent=2))
