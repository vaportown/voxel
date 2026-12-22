"""Compare the frozen speech conditions on the same 16 unseen sentences."""

import argparse
import json
from pathlib import Path
import re

if __package__:
    from .recognize import measure, recognizer
else:
    from recognize import measure, recognizer


CONDITIONS = ("teacher", "baseline", "search", "reference", "predicted", "combined")


def manifest(work):
    expected = json.loads(Path(__file__).with_name("unseen.json").read_text())
    rows = json.loads((work / "bench.json").read_text())
    if (len(expected) != 16 or not isinstance(rows, list)
            or [r["text"] for r in rows] != [r["text"] for r in expected]):
        raise ValueError("Expected all 16 unseen sentences in corpus order")
    samples = {name: [] for name in CONDITIONS}
    for row in rows:
        if set(row["files"]) != set(CONDITIONS):
            raise ValueError("Incomplete benchmark conditions")
        for name, filename in row["files"].items():
            if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.f32", filename):
                raise ValueError("Expected a local PCM basename")
            path = (work / filename).resolve(strict=True)
            if path.parent != work or not path.is_file():
                raise ValueError("PCM must be a file in the benchmark directory")
            samples[name].append((row["text"], path))
    return samples


def score(recognize, rows):
    # Feed the same normalized prediction to both evaluations in one pass.
    exact = 0
    references = iter(text[:-1].lower() for text, _ in rows)

    def normalized(path):
        nonlocal exact
        text = " ".join(recognize(path).lower().split())
        exact += text == next(references)
        return text

    result = measure(normalized, rows)
    return dict(result, sentences=len(rows), exact=exact)


def run(work, engine):
    samples = manifest(work)
    if engine == "whisper":
        if __package__:
            from .whisper_check import recognizer as whisper
        else:
            from whisper_check import recognizer as whisper
        recognize = whisper(work)
    else:
        recognize = recognizer(work)
    metrics = {name: score(recognize, rows) for name, rows in samples.items()}
    (work / (engine + ".json")).write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("engine", choices=("ctc", "whisper"))
    args = parser.parse_args()
    run(args.work.resolve(), args.engine)
