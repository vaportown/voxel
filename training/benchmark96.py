"""Compare native Kokoro, Classic, and contacts on the same 96 test sentences."""

import argparse
import json
from pathlib import Path
import random
from statistics import quantiles

if __package__:
    from . import evaluate, recognize, reference, whisper_check
else:
    import evaluate
    import recognize
    import reference
    import whisper_check


SPLITS = {"challenge": 235, "confirm": 214, "generalization": 209}
ENGINES = {"ctc": recognize, "whisper": whisper_check}
VOICES = ("kokoro", "baseline", "contacts")
PARTS = 4
RESAMPLES = 2000


def corpus():
    rows = []
    for split, words in SPLITS.items():
        # reference.challenge checks the split labels before we drop validation.
        texts = reference.challenge(confirm=split == "confirm", student=split == "generalization")[12:]
        if len(texts) != 32 or sum(len(text.split()) for text in texts) != words:
            raise ValueError(f"Expected 32 sentences and {words} words in {split}")
        for text in texts:
            rows.append(dict(index=len(rows), split=split, text=text))
    if len({row["text"] for row in rows}) != 96:
        raise ValueError("Expected 96 distinct test sentences")
    return rows


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf8")
    temp.replace(path)


def generate(work, part=None):
    rows = corpus()
    if part is not None:
        rows = rows[:48] if part == 0 else rows[48:]
    work.mkdir(parents=True, exist_ok=True)
    synthesize = reference.british(work)
    for row in rows:
        phones, pcm = synthesize(row["text"])
        (work / f"reference-{row['index']}.f32").write_bytes(pcm)
        row["phones"] = phones
    name = "reference96" if part is None else f"reference96-{part}"
    save(work / (name+".json"), rows)


def audio(work, index, voice):
    name = f"reference-{index}" if voice == "kokoro" else f"take-{index}-{voice}"
    path = work / (name + ".f32")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing local audio for {name}")
    size = path.stat().st_size
    if size % 4 or not 97 * 4 <= size <= 30 * 24000 * 4:
        raise ValueError(f"Invalid float32 audio length for {name}")
    return path


def score(work, part):
    if part not in range(PARTS):
        raise ValueError("Expected a worker number from 0 to 3")
    rows = corpus()[part::PARTS]
    takes = [{v: audio(work, row["index"], v) for v in VOICES} for row in rows]
    for engine, module in ENGINES.items():
        transcribe = module.recognizer(work)
        for row, paths in zip(rows, takes, strict=True):
            # Each decoder gets only a file path. Reference words are used at merge time.
            row[engine] = {v: " ".join(transcribe(p).lower().split()) for v, p in paths.items()}
        del transcribe
        print(f"Part {part} completed {engine} for {len(rows)} sentences", flush=True)
    save(work / f"benchmark96-{part}.json", rows)


def merge(work):
    rows = corpus()
    refs = json.loads((work / "reference96.json").read_text(encoding="utf8"))
    if (not isinstance(refs, list) or len(refs) != len(rows)
            or any(not isinstance(r, dict) or not r.get("phones")
                   or any(r.get(k) != v for k, v in row.items())
                   for r, row in zip(refs, rows))):
        raise ValueError("Kokoro reference manifest does not match corpus order")
    rendered = json.loads((work / "render96.json").read_text(encoding="utf8"))
    if rendered != [r["text"] for r in rows]:
        raise ValueError("Voxel render manifest does not match corpus order")
    for part in range(PARTS):
        path = work / f"benchmark96-{part}.json"
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing worker {part}")
        shard = json.loads(path.read_text(encoding="utf8"))
        expected = rows[part::PARTS]
        if not isinstance(shard, list) or len(shard) != len(expected):
            raise ValueError(f"Incomplete worker {part}")
        for source, row in zip(shard, expected, strict=True):
            if not isinstance(source, dict) or any(source.get(k) != v for k, v in row.items()):
                raise ValueError(f"Worker {part} does not match corpus order")
            for engine in ENGINES:
                heard = source.get(engine)
                if (not isinstance(heard, dict) or set(heard) != set(VOICES)
                        or not all(isinstance(x, str) for x in heard.values())):
                    raise ValueError(f"Missing {engine} transcripts in worker {part}")
                row[engine] = heard
    return rows


def paired(words, differences):
    """Contacts minus Classic. Resample whole sentences with both takes together."""
    rng = random.Random(421)
    pairs = list(zip(words, differences, strict=True))
    samples = []
    for _ in range(RESAMPLES):
        sizes, changes = zip(*rng.choices(pairs, k=len(pairs)))
        samples.append(sum(changes) / sum(sizes))
    bounds = quantiles(samples, n=40, method="inclusive")
    return dict(better=sum(d < 0 for d in differences), tied=differences.count(0),
                worse=sum(d > 0 for d in differences), word_edits_delta=sum(differences),
                wer_delta=sum(differences) / sum(words), wer_delta_ci95=[bounds[0], bounds[-1]],
                bootstrap_samples=RESAMPLES)


def word_edits(row, engine):
    ref = row["text"][:-1].lower().split()
    return {v: recognize.distance(ref, text.split()) for v, text in row[engine].items()}


def summarize(rows, engine):
    metrics = {}
    for voice in VOICES:
        pairs = [(r["text"], r[engine][voice]) for r in rows]
        stats = evaluate.score(lambda heard: heard, pairs)
        metrics[voice] = dict(stats, wer=stats["word_edits"] / stats["words"])
    differences = []
    for row in rows:
        edits = word_edits(row, engine)
        differences.append(edits["contacts"] - edits["baseline"])
    metrics["paired"] = paired([len(r["text"].split()) for r in rows], differences)
    return metrics


def report(work):
    rows = merge(work)
    results = {}
    for split in (*SPLITS, "combined"):
        group = rows if split == "combined" else [r for r in rows if r["split"] == split]
        results[split] = {e: summarize(group, e) for e in ENGINES}
        print(split, json.dumps(results[split]), flush=True)
    for row in rows:
        ref = row["text"][:-1].lower()
        for engine in ENGINES:
            heard = row[engine]
            edits = word_edits(row, engine)
            delta = edits["contacts"] - edits["baseline"]
            outcome = "better" if delta < 0 else "worse" if delta > 0 else "tied"
            row[engine] = dict(word_edits=edits, outcome=outcome,
                               mismatches={v: t for v, t in heard.items() if t != ref})
    results["rows"] = rows
    save(work / "benchmark96.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reference").add_argument("part", type=int, choices=range(2), nargs="?")
    commands.add_parser("score").add_argument("part", type=int, choices=range(PARTS))
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "reference":
        generate(args.work, args.part)
    elif args.command == "score":
        score(args.work, args.part)
    else:
        report(args.work)
