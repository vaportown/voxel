"""Select finalists from retained development artifacts without test data."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import shape, phase, phase_select, tournament as t
else:
    import shape, phase, phase_select, tournament as t

RUN = "51341838794"
SCREEN = ("accents", "clarity", "sequence", "strength", "refine", "split")
CONTROLS = ("m4", "n5")


def check(rows, names, split):
    expected = shape.prompts(names, split)
    if len(rows) != len(expected):
        raise ValueError("Missing development cases")
    for r, e in zip(rows, expected, strict=True):
        if any(r[key] != e[key] for key in ("text", "index", "set")):
            raise ValueError("Wrong development split")
        if set(r["heard"]) != set(names) or set(r["quality"]) != set(names):
            raise ValueError("Missing speech candidates")
        for name in names:
            if set(r["heard"][name]) != set(t.bench.ENGINES) or not 1 <= r["quality"][name]["utmos"] <= 5:
                raise ValueError("Invalid development measures")


def results(root, lanes, split, run, pins):
    scores, controls = {}, {}
    for lane in lanes:
        data = t.load(root / lane, lane)
        if str(data["run"]) != run or data["parents"] != phase.PARENTS:
            raise ValueError("Mismatched experiment")
        if data["models"] != (pins if split or lane == "refine" else
                              {k: v for k, v in pins.items() if k != "dynamic"}):
            raise ValueError("Different model weights")
        rows = data["rows"]
        names = [*CONTROLS, *data["configs"]]
        check(rows, names, split)
        for name in CONTROLS:
            transcripts = [r["heard"][name] for r in rows]
            if controls.setdefault(name, transcripts) != transcripts:
                raise ValueError("Changed reference transcripts")
        rankings = shape.ranking(rows, names)
        if rankings != data["candidates"]:
            raise ValueError("Different candidate rankings")
        scores[lane] = rankings[len(CONTROLS):]
    return scores


def shortlist(root):
    pins = dict(t.load(t.HERE, "phase-selection")["sha256"])
    pins["dynamic"] = sha256((root / "refine/dynamic.json").read_bytes()).hexdigest()
    scores = results(root, SCREEN, 0, RUN, pins)
    best = {lane: phase_select.decision(records) for lane, records in scores.items()}
    return dict(run=RUN, sha256=pins, best=best, scores=scores)


def lock(root, run, lanes):
    if tuple(lanes) != shape.SECOND:
        raise ValueError("Expected the complete second-stage panel")
    start = t.load(t.HERE, "shape-shortlist")
    scores = results(root, lanes, 1, run, start["sha256"])
    if [entry["id"] for entry in scores["duel"]] != list(start["best"].values()):
        raise ValueError("Incorrect family finalists")
    if any([r["id"] for r in scores[lane]] != [prefix + str(i) for i in range(6)]
           for lane, prefix in (("combine", "k"), ("localized", "l"))):
        raise ValueError("Missing combination")
    finalists = [entry for group in scores.values() for entry in group]
    winner = phase_select.decision(finalists)
    comparison = min((r for r in finalists if r["id"] != winner),
                     key=lambda r: (r["raw"], r["characters"], -r["utmos"]))["id"]
    return dict(winner=winner, comparison=comparison, run=run,
                sha256=start["sha256"], development=finalists)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = shortlist(root) if len(sys.argv) == 2 else lock(root, sys.argv[2], sys.argv[3:])
    print(json.dumps(data, indent=2, allow_nan=False))
