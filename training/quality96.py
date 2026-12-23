"""Choose one speech setting on validation, then compare it with frozen Contacts."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

if __package__:
    from . import benchmark96 as bench, teacher
    from .contacts import command, parallel
else:
    import benchmark96 as bench, teacher
    from contacts import command, parallel

CANDIDATES = ("pulse", "projection", "hybrid", "blend")
SETTINGS = ("baseline", *CANDIDATES)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def validation():
    texts = bench.reference.challenge()[:12]
    for name in ("unseen", "novel"):
        rows = read(Path(__file__).with_name(name + ".json"))
        if len(rows) != 16:
            raise ValueError(f"Expected 16 sentences in {name}")
        texts.extend(row["text"] for row in rows)
    distinct = {text[:-1].lower() for text in texts}
    if len(distinct) != 44 or distinct.intersection(r["text"][:-1].lower() for r in bench.corpus()):
        raise ValueError("Expected 44 distinct validation sentences separate from test")
    return texts


def decode(work, part):
    rows = [{"index": i} for i in range(part, 44, bench.PARTS)]
    for engine, module in bench.ENGINES.items():
        transcribe = module.recognizer(work)
        for row in rows:
            row[engine] = {name: transcribe(work / f"validation-{row['index']}-{name}.f32")
                           for name in SETTINGS}
        del transcribe
    bench.save(work / f"validation-{part}.json", rows)


def select(work):
    texts = validation()
    if read(work / "validation.json") != texts:
        raise ValueError("Unexpected validation render order")
    rows = []
    for part in range(bench.PARTS):
        shard = read(work / f"validation-{part}.json")
        expected = list(range(part, len(texts), bench.PARTS))
        if not isinstance(shard, list) or [r.get("index") for r in shard] != expected:
            raise ValueError(f"Incomplete validation worker {part}")
        for row in shard:
            for engine in bench.ENGINES:
                heard = row.get(engine)
                if (not isinstance(heard, dict) or set(heard) != set(SETTINGS)
                        or not all(isinstance(value, str) for value in heard.values())):
                    raise ValueError(f"Incomplete {engine} transcripts in validation worker {part}")
        rows.extend(shard)
    rows.sort(key=lambda row: row["index"])
    metrics = {}
    for engine in bench.ENGINES:
        metrics[engine] = {}
        for name in SETTINGS:
            pairs = [(text, row[engine][name]) for text, row in zip(texts, rows, strict=True)]
            metrics[engine][name] = bench.evaluate.score(lambda heard: heard, pairs)

    def rank(name):
        return tuple(sum(engine[name][key] for engine in metrics.values())
                     for key in ("word_edits", "character_edits"))

    # min keeps declaration order on a complete tie. Contacts is a control only.
    winner = min(CANDIDATES, key=rank)
    for engine in metrics.values():
        engine["contacts"] = engine.pop("baseline")
    return dict(winner=winner, candidates=list(CANDIDATES), metrics=metrics)


def prefetch(work, *, reference=False):
    # Each job gets a fresh runner. Finish pinned downloads before forking workers.
    def kokoro():
        for name in teacher.PINS:
            teacher.asset(work / "kokoro", name)

    jobs = [(bench.recognize.assets, work / "recognizer"),
            (bench.whisper_check.assets, work / "whisper")]
    if reference:
        jobs.append((kokoro,))
    parallel(*jobs)


def validate(work):
    work.mkdir(parents=True, exist_ok=True)
    prefetch(work)

    def worker(part):
        command("node", "quality96.mjs", work, str(part), "validate")
        command(sys.executable, "quality96.py", work, "decode", str(part))

    parallel(*[(worker, i) for i in range(bench.PARTS)])
    selected = select(work)
    print("Validation", json.dumps(selected))
    bench.save(work / "selection.json", selected)


def report(work, selected):
    # The original file slots are baseline = control and contacts = challenger.
    # Rename both together, including sparse transcript maps, before publishing.
    with redirect_stdout(None):
        result = bench.report(work)
    names = {"baseline": "contacts", "contacts": selected["winner"]}

    def rename(values):
        return {names.get(key, key): value for key, value in values.items()}

    for split in (*bench.SPLITS, "combined"):
        for engine in bench.ENGINES:
            result[split][engine] = rename(result[split][engine])
        print(split, json.dumps(result[split]))
    for row in result["rows"]:
        for engine in bench.ENGINES:
            for key in ("word_edits", "mismatches"):
                row[engine][key] = rename(row[engine][key])
    result.update(validation=selected, paired_delta=f"{selected['winner']} minus contacts",
                  commit=os.environ.get("GITHUB_SHA"), reference="Kokoro bf_emma")
    bench.save(work / "quality96.json", result)
    return result


def test_winner(work):
    selected = select(work)
    if selected != read(work / "selection.json"):
        raise ValueError("Validation selection changed")
    prefetch(work, reference=True)

    def render(start):
        for part in range(start, bench.PARTS, 2):
            command("node", "quality96.mjs", work, str(part), selected["winner"])

    parallel(*[(command, sys.executable, "benchmark96.py", work, "reference", str(i))
               for i in (0, 1)], (render, 0), (render, 1))
    refs = [read(work / f"reference96-{i}.json") for i in (0, 1)]
    bench.save(work / "reference96.json", refs[0] + refs[1])
    parallel(*[(command, sys.executable, "benchmark96.py", work, "score", str(i))
               for i in range(bench.PARTS)])
    report(work, selected)


def verify(current, previous):
    """Compare the two unchanged voices with a previous benchmark96.json offline."""
    changes = []
    for engine in bench.ENGINES:
        for voice in ("kokoro", "contacts"):
            for split in (*bench.SPLITS, "combined"):
                if current[split][engine][voice] != previous[split][engine][voice]:
                    changes.append((engine, voice, split))
            for row, new, old in zip(bench.corpus(), current["rows"], previous["rows"], strict=True):
                if any(new[k] != v or old[k] != v for k, v in row.items()):
                    raise ValueError("Reports have different test sentences")
                if any(new[engine][key].get(voice) != old[engine][key].get(voice)
                       for key in ("word_edits", "mismatches")):
                    changes.append((engine, voice, row["index"]))
    if changes:
        raise ValueError(f"Control differences by split or sentence index {changes}")
    print("Contacts and Kokoro matched all 96 transcripts and scores in both decoders.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    commands.add_parser("decode").add_argument("part", type=int, choices=range(bench.PARTS))
    commands.add_parser("test")
    commands.add_parser("verify").add_argument("previous", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.command == "decode":
        decode(work, args.part)
    elif args.command == "validate":
        validate(work)
    elif args.command == "test":
        test_winner(work)
    else:
        verify(read(work / "quality96.json"), read(args.previous))
