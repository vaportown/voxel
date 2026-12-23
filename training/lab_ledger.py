"""Collect speech variants across rounds without copying model weights or audio."""
import json
from pathlib import Path
import sys

if __package__:
    from . import tournament as t
else:
    import tournament as t


def counts(scores, name):
    result = {}
    for engine, stats in scores[name].items():
        result[engine] = {key: stats[key] for key in ("word_edits", "words", "exact", "hits")
                          if key in stats}
    return result


def observed(row, name, regression, final):
    row["regression"] = {k: counts(s, name) for k, s in regression.items()}
    if name == final["winner"]:
        row["fresh"] = counts(final["fresh"], name)


def original(folder):
    search, results = t.load(folder, "results"), t.load(folder, "validate")
    weights = t.load(folder, "weights")
    if search["commit"] != results["commit"] or search["previous"] != 51241943559:
        raise ValueError("Expected the original phrase search")
    for name in t.TRIALS:
        row = dict(run=51245570221, commit=search["commit"], id=name, parent=t.PINS["adapted.json"],
                   parameters=weights.get(name, dict(gesture=name)), seed=421,
                   exploration=name == search["shortlist"][-1], screen=counts(search["screen"], name))
        if name in search["shortlist"]:
            row["development"] = counts(search["develop"], name)
        if name in search["finalists"]:
            observed(row, name, results["regression"], results)
        yield row


def lab(folder):
    lock, final = t.load(folder, "locked"), t.load(folder, "final")
    if lock["winner"] != final["winner"]:
        raise ValueError("Final report differs from the locked decision")
    for lane in ("net", "air"):
        data = t.load(folder, lane)
        report = t.load(folder, "r" + lane)
        if any((r["commit"], r["run"]) != (final["commit"], final["run"]) for r in (data, report)):
            raise ValueError("Mismatched lab artifacts")
        for item in lock["ledger"]:
            if item["lane"] != lane:
                continue
            name = item["id"]
            row = dict(run=int(final["run"]), commit=final["commit"], id=name,
                       parent=lock["parent"], parameters=item["parameters"], seed=lock["seed"],
                       exploration=item["exploration"])
            if "development" in item:
                row["development"] = counts(data["scores"], name)
            if "regression" in item:
                observed(row, name, report["scores"],
                         dict(fresh=final["scores"], winner=final["winner"]))
            yield row


def combine(*rounds):
    seen = {}
    for group in rounds:
        for row in group:
            key = row["run"], row["id"]
            if key in seen and row != seen[key]:
                raise ValueError("Conflicting results for one run and variant")
            seen[key] = row
    return [seen[key] for key in sorted(seen)]


def read(folder):
    if folder.suffix == ".jsonl":
        return [json.loads(line) for line in folder.read_text().splitlines()]
    return lab(folder) if (folder / "locked.json").exists() and (folder / "final.json").exists() \
        else original(folder)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Provide one or more completed round directories or JSONL ledgers.")
    for entry in combine(*(read(Path(f)) for f in sys.argv[1:])):
        print(json.dumps(entry, sort_keys=True, allow_nan=False, separators=(",", ":")))
