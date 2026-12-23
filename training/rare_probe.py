"""Compare two frozen Voxel settings and bf_emma on 50 dictionary variants."""
from hashlib import sha256
from pathlib import Path
import re
from statistics import fmean
import sys

if __package__:
    from . import phase, shape_check, tournament as t
else:
    import phase, shape_check, tournament as t


def cases(work, winner, comparison):
    cache = work / "cache"
    for filename in ("plan.json", "adapt-report.json"):
        if sha256((cache / filename).read_bytes()).hexdigest() != t.PINS[filename]:
            raise ValueError("Wrong regression metadata")
    rows = t.previous(cache)["heldout"]
    for row in rows:
        # Cached transcripts refer to another model without matching audio.
        del row["cached"]
        row["names"] = [winner, comparison, "teacher"]
    return rows


def spacing_hit(target, transcript):
    """Join adjacent whole tokens only. Keep letters and word order intact."""
    def fold(text):
        return re.sub("[-'’]", "", text.casefold())

    letters = "".join(fold(target).split())
    if not letters:
        raise ValueError("Empty target")
    pattern = r"(?<!\S)" + r"\s*".join(map(re.escape, letters)) + r"(?!\S)"
    return bool(re.search(pattern, fold(transcript)))


def targets(rows, name, engine):
    hits = spacing = teacher = shared = lost = recovered = 0
    for row in rows:
        token = f" {row['target']} "
        text = row["heard"][name][engine]
        hit = token in f" {text} "
        reference = token in f" {row['heard']['teacher'][engine]} "
        hits += hit
        spacing += spacing_hit(row["target"], text)
        teacher += reference
        shared += not hit and not reference
        lost += not hit and reference
        recovered += hit and not reference
    return dict(hits=hits, spacingHits=spacing, teacherHits=teacher, missedWhenTeacherHit=lost,
                missedByBoth=shared, hitWhenTeacherMissed=recovered)


def report(rows, winner, comparison):
    names = [winner, comparison, "teacher"]
    if [r["index"] for r in rows] != list(range(t.REGRESSION["heldout"])):
        raise ValueError("Expected all 50 rare sentences in order")
    for r in rows:
        if (r["set"] != "heldout" or not r.get("input") or not r.get("target")
                or list(r["heard"]) != names or list(r["quality"]) != names
                or any(r["heard"][n].keys() != t.bench.ENGINES.keys() for n in names)):
            raise ValueError("Incomplete rare comparison")
    # Leave WER and raw target matching identical to other regression reports.
    scores = t.summarize(rows, baseline=comparison)
    diagnostics = {n: {e: targets(rows, n, e) for e in t.bench.ENGINES} for n in names}
    levels = {n: fmean(r["quality"][n]["equalEdges"] for r in rows) for n in names}
    return dict(winner=winner, comparison=comparison, rows=rows, scores=scores,
                quality=phase.means(rows), equalEdges=levels, targets=diagnostics)


def main(work):
    winner, comparison = shape_check.verify(work, words=True)
    prompts = cases(work, winner, comparison)
    t.quality96.prefetch(work, reference=True)
    rows = t.run(work, "fresh", prompts, renderer="shape-render.mjs")
    shape_check.rate(work, rows)
    data = report(rows, winner, comparison)
    data["selectionRun"] = t.load(work / "out", "locked")["run"]
    phase.save(work, "rare", data)
    print("Rare targets", data["targets"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
