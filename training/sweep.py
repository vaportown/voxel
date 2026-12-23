"""Spread frozen speech evaluations over runners, then score complete panels."""
from hashlib import sha256
import math
import os
from pathlib import Path
from shutil import copyfile
import sys

if __package__:
    from . import phase, shape, shape_check, tournament as t
else:
    import phase, shape, shape_check, tournament as t


FRESH = shape_check.FRESH
REGRESSION = shape_check.REGRESSION


def prefetch(work, bundle):
    # Called before the matrix on a cold cache. The workers recheck the
    # same pinned digests before loading any downloaded model.
    if bundle == "judges":
        t.parallel((t.quality96.prefetch, work), (phase.lab_quality.weights, work))
    elif bundle == "teacher":
        for name in t.teacher.PINS:
            t.teacher.asset(work / "kokoro", name)
    else:
        raise ValueError("Unknown sweep models")


def panel(work, lane):
    """Rebuild the full case list in both worker and collector from pinned inputs."""
    if lane in FRESH + REGRESSION:
        settings = shape_check.options(lane)
        names = shape_check.verify(work, **settings)
        if lane in FRESH:
            return "fresh", names, shape_check.confirm_cases(names[0], **settings)
        for name in ("plan.json", "adapt-report.json"):
            if sha256((work / "cache" / name).read_bytes()).hexdigest() != t.PINS[name]:
                raise ValueError("Wrong regression metadata")
        return "regression", names, shape_check.regression_cases(work, *names)
    if lane not in shape.SECOND + shape.EXTRA or lane == "broad":
        raise ValueError("Only frozen speech evaluations can be partitioned")
    pins = shape.verify(work)
    pins["dynamic"] = sha256((work / "out/dynamic.json").read_bytes()).hexdigest()
    if pins != t.load(t.HERE, "shape-shortlist")["sha256"]:
        raise ValueError("Unexpected fine-tune")
    configs, cases = shape.development_cases(lane)
    return "develop", (pins, configs), cases


def identity(lane, part, parts):
    if not 2 <= parts <= 6 or part not in range(parts):
        raise ValueError("Invalid sweep partition")
    return dict(lane=lane, part=part, parts=parts, run=os.environ["GITHUB_RUN_ID"],
                commit=os.environ["GITHUB_SHA"])


def replay_files(work, lane, stage):
    # Transfer one copy of the inputs needed to reconstruct the panel on the collector.
    files = [*phase.PARENTS, "out/dynamic.json", "out/context-net.json",
             "out/recurrent.json", "out/dilated.json"]
    if stage == "regression":
        files.extend(["cache/plan.json", "cache/adapt-report.json"])
    if (lane in shape_check.FLOW or lane in shape_check.FIXED or lane in ("dispersion", "cycle", "flow", "guide", "diction", "words", "wordcheck")
            or lane in ("newtext", "backtest") and (work / "out/broad-net.json").exists()):
        files.append("out/broad-net.json")
    return files


def positions(lane, length, part, parts):
    # Adjacent placetext rows match the vowel, punctuation, and sentence
    # position. A plain two-way stride would send all /p/ to one runner.
    if lane not in ("placetext", "transferplace", "feedbackrepeat") and lane not in shape_check.PAIRS:
        return range(part, length, parts)
    if lane in ("barpairs", "jetpairs", "votchoices"):
        # Compare both voicing directions in every preceding context
        # within one worker and one recognizer environment.
        width = 6 if lane == "jetpairs" else 4
        if length % width:
            raise ValueError("Incomplete consonant contrast")
        return [width * block + j for block in range(part, length // width, parts) for j in range(width)]
    # Keep the two directions on the same runner and never split a pair.
    if length % 2:
        raise ValueError("Missing listening partner")
    return [i for pair in range(part, length // 2, parts) for i in (2 * pair, 2 * pair + 1)]


def measure(work, lane, part, parts):
    header = identity(lane, part, parts)
    stage, _, cases = panel(work, lane)
    if stage == "regression":
        t.check(work / "cache")
    if part == 0 and stage == "develop":
        t.command("node", "shape-smoke.mjs", work, lane)
    # Slice only after assigning sentinels and group indices. Each runner uses
    # its own dense file positions and the usual four local decoder workers.
    t.quality96.prefetch(work, reference=stage == "fresh")
    subset = [cases[i] for i in positions(lane, len(cases), part, parts)]
    rows = t.run(work, stage, subset, renderer="shape-render.mjs")
    if stage == "fresh":
        shape_check.rate(work, rows)
    elif stage == "develop":
        phase.rating(work, stage, rows, range(len(rows)))
    bundle = work / "partial"
    bundle.mkdir()
    t.bench.save(bundle / "results.json", dict(header=header, rows=rows))
    if part == 0:
        # Only one copy of the small replay inputs. Never transfer waveforms,
        # the training set, teacher checkpoints, or downloaded decoders.
        for name in replay_files(work, lane, stage):
            (bundle / name).parent.mkdir(exist_ok=True)
            copyfile(work / name, bundle / name)


def check_row(case, row, stage):
    expected = {k: v for k, v in case.items() if k not in ("names", "cached")}
    fields = {"audio", "quality", "heard"}
    if stage == "fresh" and (case["set"] == "listening" or "alternatives" in case):
        fields.add("losses")
        if (not isinstance(row.get("losses"), dict) or list(row["losses"]) != case["names"]
                or any(not isinstance(values, list) or len(values) != len(case.get("alternatives", (None, None))) or
                       any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in values)
                       for values in row["losses"].values())):
            raise ValueError("Incomplete listening scores")
    actual = {k: v for k, v in row.items() if k not in fields}
    if actual != expected or type(row["index"]) is not int:
        raise ValueError("Unexpected prompt, order, or group")
    names = case["names"]
    if list(row.get("audio", {})) != [n for n in names if n != "teacher"]:
        raise ValueError("Missing or unexpected audio measures")
    for metrics in row["audio"].values():
        for key in ("ms", "rms", "peak", "rail"):
            value = metrics.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid audio measures")
        if not 0 < metrics["rms"] <= metrics["peak"] <= 1 or type(metrics["rail"]) is not int:
            raise ValueError("Invalid signal level")
    heard = row.get("heard", {})
    if list(heard) != list(dict.fromkeys(names + (["base"] if "cached" in case else []))):
        raise ValueError("Missing or unexpected speech candidates")
    if "cached" in case and heard["base"] != case["cached"]:
        raise ValueError("Baseline transcript changed")
    for engines in heard.values():
        if engines.keys() != t.bench.ENGINES.keys() or any(not isinstance(s, str) for s in engines.values()):
            raise ValueError("Missing recognizer result")
    if stage != "regression":
        if list(row.get("quality", {})) != names:
            raise ValueError("Incomplete quality panel")
        for metrics in row["quality"].values():
            for key in (("utmos", "equalEdges") if stage == "fresh" else ("utmos",)):
                score = metrics.get(key)
                if type(score) not in (float, int) or not 1 <= score <= 5:
                    raise ValueError("Invalid predicted quality")


def assemble(lane, stage, cases, bundles):
    # Preserve the original global ordering for paired sampling and tie breaks.
    parts = len(bundles)
    identity(lane, 0, parts)
    rows = [None] * len(cases)
    for part, bundle in enumerate(bundles):
        header = bundle.get("header", {})
        if (header != identity(lane, part, parts) or type(header["part"]) is not int
                or type(header["parts"]) is not int):
            raise ValueError("Mismatched run, revision, or partition")
        for i, row in zip(positions(lane, len(cases), part, parts), bundle["rows"], strict=True):
            check_row(cases[i], row, stage)
            rows[i] = row
    return rows


def collect(root, lane, parts):
    identity(lane, 0, parts)
    paths = [root / f"slice-phase-{lane}-{i}" for i in range(parts)]
    if set(root.iterdir()) != set(paths):
        raise ValueError("Incomplete or unexpected partition set")
    work = paths[0]
    stage, models, cases = panel(work, lane)
    rows = assemble(lane, stage, cases, [t.load(p, "results") for p in paths])
    if stage == "develop":
        pins, configs = models
        report = dict(models=pins, **shape.development_report(configs, rows))
    else:
        winner, comparison = models
        if stage == "fresh":
            report = shape_check.confirm_report(winner, rows, **shape_check.options(lane))
        else:
            report = shape_check.regression_report(winner, comparison, rows)
        report["selectionRun"] = t.load(work / "out", "locked")["run"]
    phase.save(work, lane, report)


if __name__ == "__main__":
    _, command, root, name, *args = sys.argv
    work = Path(root).resolve()
    if command == "prefetch" and not args:
        prefetch(work, name)
    elif command == "measure" and len(args) == 2:
        measure(work, name, int(args[1]), int(args[0]))
    elif command == "collect" and len(args) == 1:
        collect(work, name, int(args[0]))
    else:
        raise ValueError("Invalid sweep action or partition arguments")
