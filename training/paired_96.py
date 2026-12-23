"""Rescore a saved regression panel against its named comparison voice."""
import json
from pathlib import Path
import sys

if __package__:
    from . import benchmark96 as bench
else:
    import benchmark96 as bench


def compare(report):
    trial, control = report["winner"], report["comparison"]
    if trial == control:
        raise ValueError("Expected two distinct voices")
    prompts = bench.corpus()
    rows = [r for r in report["rows"] if r["set"] == "benchmark"]
    if [(r["index"], r["text"]) for r in rows] != [(r["index"], r["text"]) for r in prompts]:
        raise ValueError("Expected the ordered 96-sentence benchmark")
    result = {}
    for engine in bench.ENGINES:
        edits = {}
        for voice in (trial, control):
            counts = []
            for row in rows:
                transcript = row["heard"].get(voice, {}).get(engine)
                if not isinstance(transcript, str):
                    raise ValueError("Missing paired transcript")
                counts.append(bench.recognize.distance(row["text"][:-1].lower().split(),
                                                       transcript.lower().split()))
            stored = report["scores"]["benchmark"][voice][engine]
            if sum(counts) != stored["word_edits"] or stored["words"] != sum(bench.SPLITS.values()):
                raise ValueError("Paired transcripts disagree with the saved benchmark")
            edits[voice] = counts
        # Resample whole sentences with the trial and control paired.
        delta = [a - b for a, b in zip(edits[trial], edits[control], strict=True)]
        words = [len(row["text"].split()) for row in rows]
        result[engine] = dict(trial=sum(edits[trial]), control=sum(edits[control]),
                              **bench.paired(words, delta))
    return dict(trial=trial, control=control, words=sum(bench.SPLITS.values()), scores=result)


if __name__ == "__main__":
    print(json.dumps(compare(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
