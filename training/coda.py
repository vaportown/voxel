"""Fit a physical /p/ blend on separate words, then score two blind decoders."""
import argparse
import json
import math
import os
from pathlib import Path
from time import monotonic

if __package__:
    from . import benchmark96 as bench, quality96
    from .contacts import command
else:
    import benchmark96 as bench
    import quality96
    from contacts import command

GRID = [(a, b) for a in (0, 0.5, 1) for b in (0, 0.5, 1)]
CONTEXTS = ("final", "linked")
SYSTEMS = ("source", "fitted")


def examples():
    rows = json.loads(Path(__file__).with_name("coda-lines.json").read_text())
    used = {r["text"][:-1].lower() for r in bench.corpus()}
    targets = {k: set() for k in ("fit", "probe")}
    for row in rows:
        text = row["text"][:-1].lower()
        if text in used or text.split().count(row["target"]) != 1:
            raise ValueError("Expected a new sentence with one target")
        used.add(text)
        targets[row["split"]].add(row["target"])
    if targets["fit"] & targets["probe"]:
        raise ValueError("Fit and probe target words must differ")
    return rows


def render(work, split, weights):
    expected = (bench.corpus() if split == "benchmark" else
                [r for r in examples() if r["split"] == split])
    bench.save(work / "weights.json", weights)
    command("node", "coda.mjs", work, split)
    rows = json.loads((work / (split + ".json")).read_text())
    if len(rows) != (96 if split == "benchmark" else 24):
        raise ValueError("Incomplete split")
    for i, (row, ref) in enumerate(zip(rows, expected, strict=True)):
        if any(row.get(k) != ref.get(k) for k in ("text", "target")):
            raise ValueError("Missing or reordered sentence")
        if len(row["files"]) != len(weights):
            raise ValueError("Missing audio condition")
        size = None
        for k, name in enumerate(row["files"]):
            if name not in (f"{split}-{i}-{k}.f32", f"{split}-{i}-0.f32"):
                raise ValueError("Unexpected audio file")
            path = work / name
            length = path.stat().st_size
            if (path.is_symlink() or not path.is_file() or length % 4 or
                    not 388 <= length <= 30 * 24000 * 4 or size and size != length):
                raise ValueError("Invalid or unmatched audio")
            size = length
    return rows


def fit(work, rows, recognize):
    model, scores = {}, {}
    for context in CONTEXTS:
        subset = [r for r in rows if r["context"] == context]
        if len(subset) != 12:
            raise ValueError("Expected 12 examples per context")
        results = []
        for i, weights in enumerate(GRID):
            missed = edits = loss = 0
            for row in subset:
                ref = row["text"][:-1].lower()
                heard, (cost,) = recognize.compare(
                    work / row["files"][i], [ref.replace(" ", "|")])
                if not math.isfinite(cost):
                    raise ValueError("Nonfinite training loss")
                missed += row["target"] not in heard.split()
                edits += bench.recognize.distance(ref.split(), heard.split())
                loss += cost / len(ref)
            results.append(dict(weights=weights, missed=missed, edits=edits, loss=loss / len(subset)))
        # Always include unmodified Source. Lower dry fractions break exact ties.
        best = min(results, key=lambda r: (r["missed"], r["edits"], r["loss"]))
        model[context] = best["weights"]
        scores[context] = results
    return model, scores


def evaluate(work, rows, engine, recognize):
    calls = 0
    for row in rows:
        cache = {}
        for name in row["files"]:
            if name not in cache:
                cache[name] = " ".join(recognize(work / name).lower().split())
                calls += 1
        row[engine] = dict(zip(SYSTEMS, (cache[f] for f in row["files"]), strict=True))
    return calls


def summarize(rows, engine):
    stats = {}
    for name in SYSTEMS:
        pairs = [(r["text"], r[engine][name]) for r in rows]
        score = bench.evaluate.score(lambda text: text, pairs)
        score["wer"] = score["word_edits"] / score["words"]
        if "target" in rows[0]:
            score["target_hits"] = sum(r["target"] in r[engine][name].split() for r in rows)
        stats[name] = score
    words, changes = [], []
    for row in rows:
        words.append(len(row["text"].split()))
        edits = bench.word_edits(row, engine)
        changes.append(edits["fitted"] - edits["source"])
    stats["paired"] = bench.paired(words, changes)
    return stats


def run(work):
    start = monotonic()
    quality96.prefetch(work)
    train = render(work, "fit", [{k: w for k in CONTEXTS} for w in GRID])
    ctc = bench.recognize.recognizer(work)
    model, grid = fit(work, train, ctc)
    print("Fit", model, flush=True)
    settings = [{k: (0, 0) for k in CONTEXTS}, model]
    splits = {k: render(work, k, settings) for k in ("probe", "benchmark")}
    report = dict(commit=os.getenv("GITHUB_SHA"), weights=model, grid=grid,
                  fit_decodes=len(train) * len(GRID))
    for engine in bench.ENGINES:
        decoder = ctc if engine == "ctc" else bench.whisper_check.recognizer(work)
        for split, rows in splits.items():
            calls = evaluate(work, rows, engine, decoder)
            stats = summarize(rows, engine)
            print(split, engine, stats, flush=True)
            report.setdefault(split, {})[engine] = dict(stats, decodes=calls)
    for split, rows in splits.items():
        report[split]["rows"] = [{k: v for k, v in r.items() if k != "files"} for r in rows]
    report["elapsed_seconds"] = round(monotonic() - start, 2)
    bench.save(work / "coda-report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    run(args.work.resolve())
