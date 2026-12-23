"""Rank trainable and physical contrasts separately from teacher diagnostics."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
import sys
from time import monotonic

if __package__:
    from . import benchmark96 as bench, quality96, teacher, weight_search, listening_decode
    from .contacts import command, parallel
else:
    import benchmark96 as bench
    import quality96
    import teacher
    import weight_search
    import listening_decode
    from contacts import command, parallel

HERE = Path(__file__).parent
SHIFTS = ["early10", "early20", "late10", "late20"]
LOW = ["shutLow", "shutHigh", "onsetEarly", "onsetLate"]
WEIGHTS = [f"w{i:02}" for i in range(16)]
TRIALS = SHIFTS + LOW + WEIGHTS
GROUPS = ["stops", "edges", "other", "cores"]
SONGS = ["speech", "song", "speechEdges", "songEdges"]
REGRESSION = {"benchmark": 96, "heldout": 50, "probe": 24, "phrases": 24}
PINS = {
    **weight_search.PINS,
    "dimensions.json": "120702bce3f35aef1781f5e492ea6835b39a6f03eec426b3db092e43006c3a98",
    "probe.f32": "bf3681fbb5c3f3f6f8f4aede488c8cd489e461a911b3a344b86ffe5d8c97a8dc",
    "adapt-report.json": "c23e907779e74fd7fd5439ed43ae859659632fa57b6e3454507eec5376f779a2",
    "plan.json": "f022f4a460014771e896393bcd002de26b181188453ee46e1a00e7b7b5ad0b43",
}


def load(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


def check(cache):
    for name, expected in PINS.items():
        with (cache / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong phrase artifact {name}")


def items(split, names):
    groups = load(HERE, "search-lines")[split]
    rows = [(key, line) for key, lines in groups.items() for line in lines]
    return [dict(set=split, index=i, text=text, target=word, names=names)
            for i, (word, text) in enumerate(rows)]


def previous(cache):
    report = load(cache, "adapt-report")
    if report["candidateSha256"] != PINS["adapted.json"]:
        raise ValueError("Mismatched reference profiles")
    result = {}
    variants = load(cache, "plan")[400:450]
    prompts = load(HERE, "heldout")
    for split, count in REGRESSION.items():
        rows = report[split]["rows"]
        if len(rows) != count:
            raise ValueError("Incomplete reference")
        result[split] = []
        for i, row in enumerate(rows):
            prompt = dict(set=split, index=i, text=row["text"])
            if "target" in row:
                prompt["target"] = row["target"]
            if split == "heldout":
                word = variants[i].split("(")[0]
                words = prompts[i][:-1].lower().split()
                if words.count(word) != 1 or prompts[i].replace("-", " ") != row["text"]:
                    raise ValueError("Unexpected held-out variant")
                words[words.index(word)] = variants[i]
                prompt.update(input=" ".join(words) + prompts[i][-1], target=word.replace("-", " "))
            prompt["cached"] = {e: row[e]["fitted"] for e in bench.ENGINES}
            result[split].append(prompt)
    return result


def worker(work, phase, part):
    rows = load(work, phase)
    info = load(work, f"{phase}-{part}-audio")
    assigned = list(range(part, len(rows), bench.PARTS))
    if set(info) != {str(i) for i in assigned}:
        raise ValueError("Missing render shard")

    def path(i, name):
        return work / f"{phase}-{i}-{name}.f32"

    if phase == "fresh":
        synth = teacher.synthesizer(work, 1.0)
        for i in assigned:
            pcm, _ = synth(info[str(i)]["input"])
            pcm.tofile(path(i, "teacher"))
        del synth
    if phase in ("fresh", "regression") and any("nj1" in rows[i]["names"] for i in assigned):
        if __package__:
            from . import nuclei
        else:
            import nuclei
        nuclei.render(work, assigned, rows, info, path, regression=phase == "regression")
    elif phase in ("fresh", "regression") and any("pr1" in rows[i]["names"] for i in assigned):
        if __package__:
            from . import protect
        else:
            import protect
        protect.render(work, assigned, rows, info, path, regression=phase == "regression")
    elif phase in ("fresh", "regression") and any("vc1" in rows[i]["names"] for i in assigned):
        if __package__:
            from . import resynthesis
        else:
            import resynthesis
        resynthesis.render(work, assigned, rows, info, path, regression=phase == "regression")
    results = {}
    for i in assigned:
        item = info[str(i)]
        if any(path(i, name).stat().st_size != 4 * item["samples"]
               for name in rows[i]["names"] if name != "teacher"):
            raise ValueError("Mismatched render length")
        results[i] = dict(audio=item["metrics"], heard={})
    for engine, module in bench.ENGINES.items():
        if phase == "screen" and engine != "ctc":
            continue
        decoder = module.recognizer(work)
        for i in assigned:
            heard = results[i]["heard"]
            labels = None
            if phase == "fresh" and engine == "ctc" and (rows[i].get("set") == "listening" or "alternatives" in rows[i]):
                labels = listening_decode.labels(rows[i])
                results[i]["losses"] = {}
            for name in rows[i]["names"]:
                fields = heard.setdefault(name, {})
                if phase == "screen":
                    label = rows[i]["text"][:-1].upper().replace(" ", "|")
                    text, (cost,) = decoder.compare(path(i, name), [label])
                    fields["loss"] = cost / len(label)
                elif labels is not None:
                    # Decode greedily before scoring all alternatives on the same logits.
                    text, costs = decoder.compare(path(i, name), labels)
                    results[i]["losses"][name] = costs
                else:
                    text = decoder(path(i, name))
                fields[engine] = " ".join(text.lower().split())
        del decoder
    bench.save(work / f"{phase}-{part}-heard.json", results)


def run(work, phase, rows, *, renderer="search-render.mjs"):
    start = monotonic()
    bench.save(work / f"{phase}.json", rows)

    def shard(part):
        command("node", renderer, work, phase, str(part))
        command(sys.executable, "tournament.py", work, "decode", phase, str(part))

    parallel(*[(shard, part) for part in range(bench.PARTS)])
    for part in range(bench.PARTS):
        results = load(work, f"{phase}-{part}-heard")
        for i in range(part, len(rows), bench.PARTS):
            row = rows[i]
            row.update(results[str(i)])
            if set(row.pop("names")) != set(row["heard"]):
                raise ValueError("Missing condition")
            if "cached" in row:
                cached = row.pop("cached")
                if row["heard"].setdefault("base", cached) != cached:
                    raise ValueError("Fresh sentinel transcript differs from the pinned baseline")
    print(f"{phase}: {len(rows)} prompts in {monotonic()-start:.1f}s", flush=True)
    return rows


def summarize(rows, baseline=None):
    """Compare matched rows. Keep acoustic targets and text out of open decoding."""
    out = {}
    if baseline is None:
        baseline = "base" if "base" in rows[0]["heard"] else "song"
    for name in rows[0]["heard"]:
        out[name] = result = {}
        for engine in bench.ENGINES:
            if engine not in rows[0]["heard"][name]:
                continue
            pairs = [(r["text"], r["heard"][name][engine]) for r in rows]
            totals = bench.evaluate.score(lambda s: s, pairs)
            result[engine] = totals
            if "target" in rows[0]:
                totals["hits"] = sum(f" {r['target']} " in f" {text} "
                                     for r, (_, text) in zip(rows, pairs, strict=True))
            if "loss" in rows[0]["heard"][name]:
                totals["meanLoss"] = sum(r["heard"][name]["loss"] for r in rows) / len(rows)
            elif name != baseline:
                words, changes = [], []
                for row, (line, transcript) in zip(rows, pairs, strict=True):
                    ref = line[:-1].lower().split()
                    base = row["heard"][baseline][engine].split()
                    words.append(len(ref))
                    changes.append(bench.recognize.distance(ref, transcript.split()) -
                                   bench.recognize.distance(ref, base))
                totals["paired"] = bench.paired(words, changes)
    return out


def rank(metrics):
    def total(field):
        return sum(v.get(field, 0) for v in metrics.values())
    return total("word_edits"), -total("hits"), total("character_edits"), total("meanLoss")


def shortlist(metrics):
    # Retain a timing, a voicing, and a weight intervention, then the next
    # two by score. Audit one seeded draw from the rejected candidates.
    ordered = sorted(TRIALS, key=lambda n: rank(metrics[n]))
    keep = [next(n for n in ordered if n in group) for group in (SHIFTS, LOW, WEIGHTS)]
    rest = [n for n in ordered if n not in keep]
    return keep + rest[:2] + [random.Random(421).choice(rest[2:])]


def search(work, out):
    start = monotonic()
    command(sys.executable, "weight_search.py", work / "cache", out)
    solve = monotonic() - start
    screen = run(work, "screen", items("screen", ["base", *TRIALS]))
    metrics = summarize(screen)
    keep = shortlist(metrics)
    print("Six candidates", keep, flush=True)
    dev = run(work, "develop", items("develop", ["base", *keep]))
    scores = summarize(dev)
    finalists = sorted(keep, key=lambda n: rank(scores[n]))[:2]
    print("Finalists", finalists, flush=True)
    return dict(solveSeconds=solve, screen=metrics, shortlist=keep, develop=scores,
                finalists=finalists, rows=screen+dev)


def diagnose(work):
    speech = previous(work / "cache")["phrases"]
    for r in speech:
        r.update(set="oracle", names=["base", "all", *GROUPS, *["except"+k for k in GROUPS]])
    songs = [dict(set="song", text=r["text"], index=g*16+i, names=SONGS)
             for g in range(4) for i, r in enumerate(load(HERE, "novel"))]
    run(work, "diagnose", speech + songs)
    return dict(oracle=summarize(speech), song=summarize(songs),
                byScore={k: summarize(songs[i*16:(i+1)*16])
                         for i, k in enumerate(["F3-270", "F3-560", "F4-270", "F4-560"])},
                rows=speech+songs)


def validate(work, out):
    finalists = load(out, "results")["finalists"]
    if len(set(finalists)) != 2 or len(finalists) != 2 or not set(finalists) <= set(TRIALS):
        raise ValueError("Expected two distinct deployable candidates")
    sets = previous(work / "cache")
    regression = []
    for split, rows in sets.items():
        for i, r in enumerate(rows):
            r["names"] = finalists + (["base"] if i in (0, len(rows)//2, len(rows)-1) else [])
        regression.extend(rows)
    run(work, "regression", regression)
    scores = {k: summarize(rows) for k, rows in sets.items()}
    # Lock one candidate by total edits, then character edits, on the four
    # repeated regression sets. No fresh sentence enters that decision.
    def key(n):
        return tuple(sum(e[field] for s in scores.values() for e in s[n].values())
                     for field in ("word_edits", "character_edits"))
    winner = min(finalists, key=key)
    print("Locked winner", winner, key(winner), flush=True)
    bench.save(out / "locked.json", dict(winner=winner, regression=scores))
    fresh = run(work, "fresh", items("fresh", ["base", winner, "shipping", "teacher"]))
    return dict(regression=scores, winner=winner, fresh=summarize(fresh), rows=regression+fresh)


def main(work, lane):
    cache, out = work / "cache", work / "out"
    out.mkdir(exist_ok=True)
    if lane != "classic":
        check(cache)
    quality96.prefetch(work, reference=lane == "validate")
    if lane == "classic":
        # Independent post-selection comparison. Skip fitting and teacher inference.
        rows = run(work, "classic", items("fresh", ["classic"]))
        result = dict(rows=rows, fresh=summarize(rows, baseline="classic"))
    elif lane == "search":
        result = search(work, out)
    elif lane == "diagnose":
        result = diagnose(work)
    elif lane == "validate":
        result = validate(work, out)
    else:
        raise ValueError("Unknown research lane")
    result.update(commit=os.getenv("GITHUB_SHA"))
    if lane != "classic":
        result["previous"] = 51241943559
    bench.save(out / ("results.json" if lane == "search" else lane + ".json"), result)


if __name__ == "__main__":
    work, stage, *args = sys.argv[1:]
    if stage == "decode":
        worker(Path(work), args[0], int(args[1]))
    else:
        main(Path(work), stage)
