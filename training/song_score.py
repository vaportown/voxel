"""Score speech and singing at two registers and two tempos on the same text."""

import argparse
import json
from pathlib import Path
import re

if __package__:
    from . import recognize, whisper_check
    from .evaluate import score
else:
    import recognize
    import whisper_check
    from evaluate import score


def manifests(work):
    expected = [row["text"] for row in json.loads(Path(__file__).with_name("novel.json").read_text())]
    seen = set()
    batches = {}
    for group in ("low-short", "low-long", "high-short", "high-long"):
        rows = json.loads((work / f"{group}.json").read_text())
        if (len(expected) != 16 or not isinstance(rows, list)
                or [r["text"] for r in rows] != expected):
            raise ValueError(f"Expected all 16 novel sentences in corpus order for {group}")
        samples = {"speech": [], "sung": []}
        for row in rows:
            if not isinstance(row["files"], dict) or row["files"].keys() != samples.keys():
                raise ValueError("Expected both speech and sung conditions")
            for name, filename in row["files"].items():
                if not isinstance(filename, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+\.f32", filename):
                    raise ValueError("Expected a local PCM basename")
                path = work / filename
                if path.is_symlink() or not path.is_file():
                    raise ValueError("Expected a PCM file in the benchmark directory")
                if path in seen:
                    raise ValueError("Each benchmark take requires a distinct filename")
                seen.add(path)
                samples[name].append((row["text"], path))
        batches[group] = samples
    return batches


def run(work, engine):
    batches = manifests(work)
    transcribe = (recognize if engine == "ctc" else whisper_check).recognizer(work)
    metrics = {}
    for group, samples in batches.items():
        metrics[group] = {name: score(transcribe, rows) for name, rows in samples.items()}
        print(engine, group, json.dumps(metrics[group]), flush=True)
    (work / f"song-{engine}.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("engine", choices=("ctc", "whisper"))
    args = parser.parse_args()
    run(args.work.resolve(), args.engine)
