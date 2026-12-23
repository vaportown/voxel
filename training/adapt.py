"""Gate pilot decoding on acoustic errors. Measure the follow-up against the saved pilot."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic

if __package__:
    from . import coda, experiment, replay, ridge, teacher
    from .contacts import command, parallel
else:
    import coda
    import experiment
    import replay
    import ridge
    import teacher
    from contacts import command, parallel

bench = coda.bench


def load(work, name):
    return json.loads((work / (name + ".json")).read_text())


def advance(report):
    return all(report[k]["after"] < report[k]["before"] for k in ("drills", "ordinary"))


def worker(work, part):
    # Each worker loads each decoder once and transcribes both evaluation sets.
    for name, module in bench.ENGINES.items():
        decoder = module.recognizer(work)
        for split in ("probe", "benchmark"):
            rows = load(work, split)[part::bench.PARTS]
            coda.evaluate(work, rows, name, decoder)
            bench.save(work / f"{split}-{part}-{name}.json", rows)
        del decoder


def combine(work, split):
    expected = (bench.corpus() if split == "benchmark" else
                [r for r in coda.examples() if r["split"] == split])
    rows = [{k: v for k, v in r.items() if k in ("text", "target")} for r in expected]
    report = {"rows": rows}
    for name in bench.ENGINES:
        for part in range(bench.PARTS):
            results = load(work, f"{split}-{part}-{name}")
            for row, result in zip(rows[part::bench.PARTS], results, strict=True):
                if any(row.get(k) != result.get(k) for k in ("text", "target")):
                    raise ValueError("Incorrect transcript order")
                row[name] = result[name]
        report[name] = coda.summarize(rows, name)
    return report


def run(work, cache, previous=None):
    command("node", "adapt.mjs", work, "prepare", *([previous] if previous else []))
    if previous:
        replay.check_pilot(work, previous)
        cache = previous
    if cache:
        manifest = load(work, "manifest")
        # The old acoustic cache already includes the ordinary probes.
        ordinary = [r["text"] for key in ("unseen", "novel")
                    for r in load(Path(__file__).parent, key)]
        if [r["text"] for r in manifest[-32:]] != ordinary:
            raise ValueError("Ordinary probe mismatch")
        bench.save(work / "manifest.json", manifest[:-32])
    for name in teacher.PINS:
        teacher.asset(work / "kokoro", name)
    start = monotonic()
    parallel(*[(command, sys.executable, "adapt.py", work, "labels", str(i))
               for i in range(bench.PARTS)])
    command("node", "contacts.mjs", work, "features", "drills")
    shape = load(work, "dimensions")
    shape["drillProbes"] = load(work, "drill-count")
    if cache:
        if cache == work or shape["probe"]["rows"] != shape["drillProbes"]:
            raise ValueError("Expected a separate replay directory and only drill probes")
        if previous:
            replay.append(work, cache, shape)
        else:
            replay.combine(work, cache, shape)
    bench.save(work / "dimensions.json", shape)
    seconds = monotonic() - start
    ridge.fit(work, load(previous, "adapted") if previous else None)
    result = load(work, "ridge")
    result.update(featureSeconds=round(seconds, 3), commit=os.getenv("GITHUB_SHA"),
                  advance=advance(result))
    bench.save(work / "ridge.json", result)
    print(result, flush=True)
    if not previous and result["advance"]:
        score(work)


def score(work, previous=None):
    coda.quality96.prefetch(work)
    command("node", "adapt.mjs", work, "render", *([previous] if previous else []))
    parallel(*[(command, sys.executable, "adapt.py", work, "decode", str(i))
               for i in range(bench.PARTS)])
    report = {s: combine(work, s) for s in ("probe", "benchmark")}
    if previous:
        report["source"] = "75-pronunciation pilot"
    bench.save(work / "adapt-report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("labels", "decode", "run", "score"))
    parser.add_argument("part", type=int, nargs="?", choices=range(bench.PARTS))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replay", type=Path)
    group.add_argument("--previous", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    previous = args.previous.resolve() if args.previous else None
    if args.stage == "run":
        run(work, args.replay.resolve() if args.replay else None, previous)
    elif args.stage == "score":
        score(work, previous)
    elif args.stage == "labels":
        experiment.labels(work, args.part, bench.PARTS, tokens=True)
    else:
        worker(work, args.part)
