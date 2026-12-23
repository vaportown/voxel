"""Lock the speech comparison from downloaded development reports alone."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import lab, phase, tournament as t
else:
    import lab, phase, tournament as t

# Each directory is one unmodified research-phase-* artifact.
ROUNDS = {
    "51334585251": ("wide", "blends", "synths"),
    "51335491340": ("pulses", "filters"),
    "51336299880": ("gru", "conv", "aligned"),
    "51336611787": ("impulses", "details"),
}
WEIGHTS = {"context-net": "aligned", "recurrent": "gru", "dilated": "conv"}


def decision(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate or empty development results")

    def key(r):
        return (r["bounded"] / (2 * r["words"]) - .15 * r["utmos"],
                r["raw"], r["characters"], r["id"])
    return min(rows, key=key)["id"]


def select(root):
    pins = {name: sha256((root / lane / (name + ".json")).read_bytes()).hexdigest()
            for name, lane in WEIGHTS.items()}
    if pins["context-net"] != phase.CONTEXT:
        raise ValueError("Unexpected context fit")
    expected = [r["text"] for r in phase.prompts([])]
    words = sum(len(s.split()) for s in expected)
    selection = []
    controls = {}
    for run, lanes in ROUNDS.items():
        for lane in lanes:
            data = t.load(root / lane, lane)
            rows = data["rows"]
            if str(data["run"]) != run or data["parents"] != phase.PARENTS:
                raise ValueError("Wrong development lineage")
            if [r["text"] for r in rows] != expected or [
                    i for i, row in enumerate(rows) if "quality" in row] != list(range(0, 24, 2)):
                raise ValueError("Different development corpus")
            for name in ("d2", "incumbent"):
                transcripts = [r["heard"][name] for r in rows]
                if controls.setdefault(name, transcripts) != transcripts:
                    raise ValueError("Different control transcripts")
            quality = phase.means(rows)
            for name in list(data["configs"]) + (["n5"] if lane == "aligned" else []):
                # Use the retained n5 measurements from the second fit.
                if lane == "wide" and name == "n5":
                    continue
                bounded, _, raw, chars = lab.cost(rows, name)
                selection.append(dict(id=name, lane=lane, run=run, words=words,
                                      bounded=bounded, raw=raw, characters=chars, utmos=quality[name]))
    winner = decision(selection)
    comparison = min((r for r in selection if r["id"] != winner),
                     key=lambda r: (r["raw"], r["characters"], -r["utmos"]))["id"]
    return dict(winner=winner, comparison=comparison, sha256=pins, development=selection)


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1])), indent=2, allow_nan=False))
