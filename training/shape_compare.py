"""Check for a development gain on both recognizers before testing new text."""
from pathlib import Path
import json
import sys

if __package__:
    from . import shape, phase, phase_select, shape_select, tournament as t
else:
    import shape, phase, phase_select, shape_select, tournament as t

RUN = "51345154227"
RANGE_RUN = "51346530870"
LANES = {"edges": "eg", "weights": "wt", "cues": "h"}


def choose(rows):
    control = next(r for r in rows if r["id"] == "k4")
    possible = [r for r in rows if r["id"] not in ("k4", "m4")
                and r["raw"] < control["raw"] and r["utmos"] >= control["utmos"] - .03
                and all(r[e] <= control[e] for e in t.bench.ENGINES)]
    return phase_select.decision(possible) if possible else None


def select(root, panel="clarify"):
    if panel not in ("clarify", "ranges"):
        raise ValueError("Unknown development panel")
    lanes, run = ({"ranges": "rp"}, RANGE_RUN) if panel == "ranges" else (LANES, RUN)
    entries, controls = [], {}
    pins = t.load(t.HERE, "shape-selection")["sha256"]
    for lane, prefix in lanes.items():
        data = t.load(root / lane, lane)
        names = ["m4", "k4"] + [prefix + str(i) for i in range(4)]
        if (str(data["run"]) != run or data["parents"] != phase.PARENTS or
                data["models"] != pins or list(data["configs"]) != names[2:]):
            raise ValueError("Different clarity experiment")
        rows = data["rows"]
        for split in (0, 1):
            ids = {r["index"] for r in shape.prompts(names, split)}
            shape_select.check([r for r in rows if r["index"] in ids], names, split)
        if [r["index"] for r in rows] != list(range(48)):
            raise ValueError("Different clarity panel")
        records = shape.ranking(rows, names)
        if records != data["candidates"]:
            raise ValueError("Different candidate rankings")
        for record in records:
            n = record["id"]
            if n in names[:2]:
                heard = [r["heard"][n] for r in rows]
                if heard != controls.setdefault(n, heard):
                    raise ValueError("Different control transcripts")
                if lane != next(iter(lanes)):
                    continue
            edits = {e: sum(t.bench.recognize.distance(r["text"][:-1].lower().split(),
                                                       r["heard"][n][e].split()) for r in rows)
                     for e in t.bench.ENGINES}
            entries.append({**record, **edits})
    return dict(run=run, sha256=pins, winner=choose(entries), development=entries)


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1]), *sys.argv[2:]), allow_nan=False, indent=2))
