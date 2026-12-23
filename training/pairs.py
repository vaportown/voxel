"""Measure both directions of the word pairs in the offline listening test."""

import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .recognize import recognizer
else:
    from recognize import recognizer


def summarize(rows):
    # Swap the two labels as a unit. A constant preference for one spelling
    # cancels because each assignment uses both spellings exactly once.
    both = matched = 0
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        both += a["correct"] and b["correct"]
        matched += a["margin"] + b["margin"] > 0
    return dict(correct=sum(r["correct"] for r in rows), both=both, matched=matched,
                exact=sum(r["word"] == r["transcript"] for r in rows), rows=rows)


def evaluate(work, compare):
    manifest = json.loads((work / "pairs.json").read_text())
    settings, pairs = manifest["settings"], manifest["pairs"]
    expected = ["speech-dry", "speech-speech"] + [
        f"singing-{model}-{pitch}" for pitch in (60, 67)
        for model in ("dry", "speech", "sung")
    ]
    if settings != expected or len(pairs) != 12:
        raise ValueError("Expected eight listening conditions and twelve pairs")
    if any(not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
           or any(not isinstance(w, str) or not re.fullmatch("[a-z]+", w) for w in pair)
           for pair in pairs) or len({tuple(sorted(p)) for p in pairs}) != len(pairs):
        raise ValueError("Expected distinct pairs of English words")
    results = {}
    i = 0
    for name in settings:
        rows = []
        for pair in pairs:
            for target in (0, 1):
                path = work / f"choice-{i}.f32"
                i += 1
                if path.is_symlink() or not path.is_file() or not 400 <= path.stat().st_size <= 192000 or path.stat().st_size % 4:
                    raise ValueError("Missing or invalid mono float take")
                transcript, losses = compare(path, pair)
                if len(losses) != 2 or not all(math.isfinite(x) for x in losses):
                    raise ValueError("Expected two finite sequence losses")
                margin = losses[1-target] - losses[target]
                rows.append(dict(word=pair[target], alternative=pair[1-target], transcript=transcript,
                                 correct=margin > 0, margin=margin))
        results[name] = summarize(rows)
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    report = evaluate(root, recognizer(root).compare)
    for setting, group in report.items():
        print(setting, group["correct"], "of 24 choices,", group["both"],
              "of 12 pairs both ways,", group["matched"], "of 12 matched,",
              group["exact"], "exact transcripts")
    (root / "pairs-metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
