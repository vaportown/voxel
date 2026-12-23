"""Fit one projection and compare with a saved reference on independent probes."""
import argparse
from hashlib import sha256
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


def splits(heldout, phrases=False):
    if phrases:
        return ("probe", "benchmark", "heldout", "phrases")
    return ("heldout",) if heldout else ("probe", "benchmark")


def worker(work, part, heldout=False, phrases=False):
    # Load each decoder once per worker for all requested evaluation sets.
    for name, module in bench.ENGINES.items():
        decoder = module.recognizer(work)
        for split in splits(heldout, phrases):
            rows = load(work, split)[part::bench.PARTS]
            coda.evaluate(work, rows, name, decoder)
            if split == "phrases":
                # These aligned references already exist from feature extraction.
                manifest = load(work, "manifest")
                probes = [(i, row["text"]) for i, row in enumerate(manifest)
                          if row["split"] == "probe"]
                for row, (index, text) in zip(rows, probes[part::bench.PARTS], strict=True):
                    if row["text"] != text:
                        raise ValueError("Misaligned phrase reference")
                    row[name]["teacher"] = " ".join(
                        decoder(work / f"{index}-teacher.f32").lower().split())
            bench.save(work / f"{split}-{part}-{name}.json", rows)
        del decoder


def combine(work, split):
    if split == "phrases":
        groups = load(Path(__file__).parent, "phrases")["probe"]
        expected = [dict(text=t, target=w) for w, texts in groups.items() for t in texts]
    elif split == "heldout":
        prompts = load(Path(__file__).parent, "heldout")
        expected = [{"text": text.replace("-", " ")} for text in prompts]
    elif split == "benchmark":
        expected = bench.corpus()
    else:
        expected = [r for r in coda.examples() if r["split"] == split]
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
        if split == "phrases":
            pairs = [(r["text"], r[name]["teacher"]) for r in rows]
            teacher_score = bench.evaluate.score(lambda text: text, pairs)
            report[name]["teacher"] = dict(
                teacher_score, wer=teacher_score["word_edits"] / teacher_score["words"],
                target_hits=sum(r["target"] in r[name]["teacher"].split() for r in rows))
    return report


def run(work, cache, previous=None, *, phrases=False):
    if phrases and (previous is None or previous == work or cache is not None):
        raise ValueError("Phrases require a separate --previous continuation cache")
    command("node", "adapt.mjs", work, "phrases" if phrases else "prepare",
            *([previous] if previous else []))
    if previous:
        replay.check_pilot(work, previous, phrases=phrases)
        cache = previous
    if cache and not phrases:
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
    if phrases:
        shape["phraseProbes"] = 24
    else:
        shape["drillProbes"] = load(work, "drill-count")
    if cache:
        expected_probes = shape["phraseProbes" if phrases else "drillProbes"]
        if cache == work or shape["probe"]["rows"] != expected_probes:
            raise ValueError("Expected a separate replay directory and only new probes")
        if previous:
            replay.append(work, cache, shape)
        else:
            replay.combine(work, cache, shape)
    bench.save(work / "dimensions.json", shape)
    seconds = monotonic() - start
    ridge.fit(work, previous)
    result = load(work, "ridge")
    result.update(featureSeconds=round(seconds, 3), commit=os.getenv("GITHUB_SHA"),
                  advance=advance(result))
    bench.save(work / "ridge.json", result)
    print(result, flush=True)
    if not previous and result["advance"]:
        score(work)


def score(work, previous=None, heldout=False):
    shape = load(work, "ridge")["shape"] if heldout else load(work, "dimensions")
    replay.reference(shape, previous)
    phrases = "phraseProbes" in shape
    if heldout:
        if (not previous or shape["freshDrillProbes"] != 22 or shape["train"]["rows"] != 607
                or sha256((work / "plan.json").read_bytes()).hexdigest() != replay.PLAN):
            raise ValueError("Expected the 300-pronunciation continuation and matching plan")
    stage, decoder = ("heldout", "transcribe") if heldout else ("render", "decode")
    if phrases:
        stage = decoder = "connected"
    command("node", "adapt.mjs", work, stage, *([previous] if previous else []))
    coda.quality96.prefetch(work)
    parallel(*[(command, sys.executable, "adapt.py", work, decoder, str(i))
               for i in range(bench.PARTS)])
    report = {s: combine(work, s) for s in splits(heldout, phrases)}
    if previous:
        report["source"] = "300-pronunciation continuation" if phrases else "75-pronunciation pilot"
        report["candidateSha256"] = sha256((work / "adapted.json").read_bytes()).hexdigest()
    bench.save(work / ("heldout-report.json" if heldout else "adapt-report.json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("labels", "decode", "run", "score", "heldout", "transcribe", "phrases", "connected"))
    parser.add_argument("part", type=int, nargs="?", choices=range(bench.PARTS))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replay", type=Path)
    group.add_argument("--previous", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    previous = args.previous.resolve() if args.previous else None
    if args.stage in ("run", "phrases"):
        run(work, args.replay.resolve() if args.replay else None, previous,
            phrases=args.stage == "phrases")
    elif args.stage in ("score", "heldout"):
        score(work, previous, args.stage == "heldout")
    elif args.stage == "labels":
        experiment.labels(work, args.part, bench.PARTS, tokens=True)
    else:
        worker(work, args.part, args.stage == "transcribe", args.stage == "connected")
