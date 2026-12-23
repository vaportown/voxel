"""Measure a separately loaded neural vocoder on the physical speech waveforms."""
import json
from pathlib import Path
from time import monotonic

if __package__:
    from . import field_audit
else:
    import field_audit


NAMES = ("vc1","vc0","fd1","sm2","teacher")
SOURCES = {"vc1":"fd1", "vc0":"sm2"}
PANELS = ("resynthesis", "rebuild", "restore")


def sentences(panel="resynthesis"):
    if panel not in PANELS:
        raise ValueError("Unknown resynthesis panel")
    groups = json.loads(Path(__file__).with_name(panel + "-lines.json").read_bytes())
    return field_audit.panel(groups,NAMES)


def render(work, assigned, rows, info, path, *, regression=False):
    import numpy as np
    if __package__:
        from . import vocoder
    else:
        import vocoder
    synth = vocoder.predictor(work)
    for i in assigned:
        names = rows[i]["names"]
        if regression:
            if len(names) != len(set(names)) or set(names) not in ({"vc1", "sm2"}, {"vc1", "sm2", "base"}):
                raise ValueError("Unexpected regression voices")
        elif names != list(NAMES):
            raise ValueError("Unexpected resynthesis voices")
        item = info[str(i)]
        raw = item["metrics"]
        scored = [n for n in names if n != "teacher"]
        if set(raw) != {SOURCES.get(n, n) for n in scored}:
            raise ValueError("Missing or unexpected source render")
        variants = dict(raw)
        for name, source in SOURCES.items():
            if name not in scored:
                continue
            source_file = path(i,source)
            if source_file.stat().st_size != 4 * item["samples"]:
                raise ValueError("Mismatched vocoder input length")
            pcm = np.fromfile(source_file, dtype="<f4")
            start = monotonic()
            result = synth(pcm)
            extra = (monotonic()-start)*1000
            if (result.shape != pcm.shape or result.dtype != np.float32 or not np.isfinite(result).all()
                    or not 0 < np.abs(result).max() <= 1 or np.array_equal(result,pcm)):
                raise ValueError("Invalid resynthesis")
            result.tofile(path(i,name))
            # Both timings exclude model loading and disk access.
            variants[name] = dict(peak=float(np.abs(result).max()), rms=float(np.sqrt((result**2).mean())),
                                  rail=int((np.abs(result)>=.999).sum()), ms=raw[source]["ms"]+extra,
                                  vocoderMs=extra, seconds=len(pcm)/24000)
        # Regression uses fd1 only to make vc1. Keep the original comparison
        # order and optional baseline sentinel in the scored row.
        item["metrics"] = {n: variants[n] for n in scored}


def summarize(report, panel="resynthesis"):
    audit = field_audit.measure(report,NAMES,sentences(panel))
    rows = report["rows"]
    cost = {}
    for name,source in SOURCES.items():
        values = [r["audio"][name] for r in rows]
        seconds = sum(r["seconds"] for r in values)
        extra = sum(r["vocoderMs"] for r in values)
        total = sum(r["ms"] for r in values)
        if (not 0 < extra < total or not seconds > 0 or
                any(abs(r["audio"][source]["ms"]+v["vocoderMs"]-v["ms"])>1e-6
                    for r,v in zip(rows,values,strict=True))):
            raise ValueError("Invalid vocoder timing")
        cost[name] = dict(seconds=seconds, source=source, extraMsPerSecond=extra/seconds,
                          totalMsPerSecond=total/seconds)
    audit["cost"] = cost
    return audit


def confirmation(first, second):
    # Keep the panel that motivated this follow-up outside the estimate.
    if (not first.get("run") or not first.get("commit") or
            any(first.get(k) != second.get(k) for k in ("run", "commit", "parents"))):
        raise ValueError("Mixed confirmation runs")
    rows, planned = [], []
    for report, label in ((first, "rebuild"), (second, "restore")):
        if report.get("winner") != NAMES[0] or report.get("selectionRun") != "fixed-resynthesis":
            raise ValueError("Unexpected confirmation model")
        rows.extend(report["rows"])
        planned.extend(sentences(label))
    return field_audit.measure(dict(winner=NAMES[0], rows=rows), NAMES, planned)


if __name__ == "__main__":
    import sys
    _, first, second = sys.argv
    print(json.dumps(confirmation(json.loads(Path(first).read_bytes()), json.loads(Path(second).read_bytes())),
                     indent=2, allow_nan=False))
