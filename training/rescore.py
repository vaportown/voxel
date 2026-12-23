"""Audit paired comparisons from saved transcripts without running either decoder."""
from pathlib import Path
import sys

if __package__:
    from . import tournament as t
else:
    import tournament as t

# Secondary sensitivity check only. Do not collapse homophones or edit the
# decoder transcripts used to rank candidates.
SPELLINGS = {
    "neighbour": "neighbor", "neighbours": "neighbors", "neighbourhood": "neighborhood",
    "colour": "color", "colours": "colors", "favourite": "favorite", "centre": "center",
    "theatre": "theater", "metre": "meter", "grey": "gray", "travelling": "traveling",
    "flavour": "flavor", "flavours": "flavors", "flavourists": "flavorists",
}


def compare(rows, name, baseline, engine):
    """Keep repeated lyrics and target words together in paired draws."""
    def tokens(text, fold):
        return [SPELLINGS.get(w, w) if fold else w for w in text.split()]

    groups = {}
    costs = {k: [0, 0] for k in (baseline, name)}
    improved = regressed = 0
    for row in rows:
        ref = row["text"][:-1].lower()
        key = row.get("target", ref)
        group = groups.setdefault(key, [0, 0])
        group[0] += len(ref.split())
        difference = 0
        for n, sign in ((baseline, -1), (name, 1)):
            heard = row["heard"][n][engine]
            for fold in (False, True):
                errors = t.bench.recognize.distance(tokens(ref, fold), tokens(heard, fold))
                costs[n][int(fold)] += errors
                if not fold:
                    difference += sign * errors
        improved += difference < 0
        regressed += difference > 0
        group[1] += difference
    sizes, deltas = zip(*groups.values())
    return dict(words=sum(sizes), groups=len(groups), sentences=len(rows),
                improved=improved, regressed=regressed,
                raw={k: v[0] for k, v in costs.items()}, spelling={k: v[1] for k, v in costs.items()},
                pairedGroups=t.bench.paired(sizes, list(deltas)))


def rescore(report):
    sets = {}
    for row in report["rows"]:
        sets.setdefault(row["set"], []).append(row)
    result = {}
    for split, rows in sets.items():
        baseline = "song" if split == "song" else "base"
        if split == "fresh" and report["winner"] not in rows[0]["heard"]:
            raise ValueError("Missing locked challenger")
        result[split] = {
            n: {e: compare(rows, n, baseline, e) for e in t.bench.ENGINES}
            for n in rows[0]["heard"] if n != baseline}
    return result


def audit(work):
    output = {}
    source = None
    expected = {"diagnose": {"oracle": 24, "song": 64},
                "validate": {**t.REGRESSION, "fresh": 48}}
    for key, splits in expected.items():
        data = t.load(work, key)
        pair = data["commit"], data["previous"]
        if source is not None and pair != source:
            raise ValueError("Mismatched experiment revisions")
        source = pair
        indices = {split: [] for split in splits}
        for row in data["rows"]:
            indices[row["set"]].append(row["index"])
        if any(indices[k] != list(range(n)) for k, n in splits.items()):
            raise ValueError("Missing or reordered paired observations")
        output.update(rescore(data))
    t.bench.save(work / "paired.json", output)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
