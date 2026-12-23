"""Isolate changes to Voxel's speech source under one frozen reconstruction."""
import json
import math
from pathlib import Path
import sys
from time import monotonic

if __package__:
    from . import field_audit, join_audit, protect
else:
    import field_audit, join_audit, protect

PANELS = {"fieldnuclei": "nuclei", "fieldjoins": "joins"}
# The single-factor renders are replaced in place after reading their dry inputs.
SOURCES = {"nj1": "nj0", "njv": "njv", "njw": "njw", "pr1": "fd1"}
NAMES = (*SOURCES, "nj0", "fd1", "sm2", "teacher")
REPEAT = ("nj1", "pr1", "sm2")


def sentences(lane):
    path = Path(__file__).with_name(PANELS[lane] + "-lines.json")
    return field_audit.panel(json.loads(path.read_bytes()), NAMES)


def render(work, assigned, rows, info, path, *, regression):
    import numpy as np
    if __package__:
        from . import vocoder
    else:
        import vocoder
    synth = vocoder.predictor(work)
    for i in assigned:
        item = info[str(i)]
        raw = item["metrics"]
        names = rows[i]["names"]
        expected = list(REPEAT if regression else NAMES)
        if regression and "base" in names:
            expected.append("base")
        inputs = {SOURCES.get(n, n) for n in names if n != "teacher"}
        if names != expected or set(raw) != inputs:
            raise ValueError("Unexpected nucleus comparison")
        for name in names:
            if name not in SOURCES:
                continue
            key = SOURCES[name]
            x = np.fromfile(path(i, key), dtype="<f4")
            if len(x) != item["samples"]:
                raise ValueError("Incomplete nucleus render")
            start = monotonic()
            decoded = synth(x)
            middle = monotonic()
            y = protect.restore(x, decoded, item["obstruents"], "pr1")
            end = monotonic()
            if y.shape != x.shape or not np.isfinite(y).all() or not 0 < np.abs(y).max() <= 1:
                raise ValueError("Invalid reconstructed speech")
            y.tofile(path(i, name))
            raw[name] = dict(ms=raw[key]["ms"] + (end-start)*1000, peak=float(np.abs(y).max()),
                             rail=int((np.abs(y) >= .999).sum()), rms=float(np.sqrt((y.astype(float)**2).mean())),
                             seconds=len(y)/protect.RATE, vocoderMs=(middle-start)*1000, correctionMs=(end-middle)*1000)
        item["metrics"] = {n: raw[n] for n in names if n != "teacher"}


def confirmation(first, second, dictionary_path):
    if any(not first.get(k) or first[k] != second.get(k) for k in ("run", "commit", "parents")):
        raise ValueError("Mixed evaluations")
    rows, prompts = [], []
    for report, lane in zip((first, second), PANELS, strict=True):
        if report.get("selectionRun") != "fixed-nuclei" or report.get("winner") != "nj1":
            raise ValueError("Unexpected source model")
        if len(report["rows"]) != 48:
            raise ValueError("Expected 48 sentences in each panel")
        rows.extend(report["rows"])
        prompts.extend(sentences(lane))
    if len(rows) != 96 or len({r["text"] for r in rows}) != 96:
        raise ValueError("Expected 96 distinct sentences")
    result = field_audit.measure(dict(winner="nj1", rows=rows), NAMES, prompts)
    combined = result["combined"]
    # Score the same sentence draws with each diagnostic as the first
    # voice. Keep these comparisons separate from the primary nj1 vs pr1.
    combined["diagnostics"] = {}
    for candidate, baseline in (("nj0", "fd1"), ("njv", "pr1"), ("njw", "pr1")):
        order = (candidate, *(n for n in NAMES if n != candidate))
        trial = field_audit.measure(dict(winner=candidate, rows=rows), order, prompts)
        combined["diagnostics"][candidate] = dict(baseline=baseline, paired=trial["combined"]["paired"][baseline])
    combined["lexical"] = join_audit.measure(rows, NAMES, dictionary_path)
    keys = ("ms", "vocoderMs", "correctionMs")
    combined["timing"] = {}
    seconds = sum(r["audio"]["pr1"]["seconds"] for r in rows)
    for name in SOURCES:
        samples = [r["audio"][name] for r in rows]
        for row, trial in zip(rows, samples, strict=True):
            if (trial["seconds"] != row["audio"]["pr1"]["seconds"] or trial["seconds"] <= 0
                    or not all(math.isfinite(trial[k]) and trial[k] >= 0 for k in keys)
                    or trial["ms"] < trial["vocoderMs"] + trial["correctionMs"]):
                raise ValueError("Mismatched duration or invalid render cost")
        combined["timing"][name] = {k: sum(s[k] for s in samples)/seconds for k in keys}
    return result


if __name__ == "__main__":
    _, first, second, dictionary = sys.argv
    print(json.dumps(confirmation(json.loads(Path(first).read_bytes()), json.loads(Path(second).read_bytes()),
                                  dictionary), indent=2, allow_nan=False))
