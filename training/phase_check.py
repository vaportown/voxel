"""Verify the locked model and measure word errors and quality on matched texts."""
from hashlib import sha256
from pathlib import Path
import sys

if __package__:
    from . import phase, phase_audit, tournament as t
    from .phase_select import decision
else:
    import phase, phase_audit, tournament as t
    from phase_select import decision


def lock(work, manifest):
    winner = decision(manifest["development"])
    if winner != manifest["winner"]:
        raise ValueError("Development selection does not match the locked candidate")
    for name in ("context-net", "recurrent", "dilated"):
        path = work / "out" / (name + ".json")
        if sha256(path.read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise ValueError("Wrong sequence weights for " + name)
    t.bench.save(work / "out/locked.json", manifest)
    return winner


def confirm(work, winner):
    names = list(dict.fromkeys([winner, "n5", "d2", "incumbent", "teacher"]))
    cases = [dict(index=i, set=group, text=text, names=names)
             for i, (group, text) in enumerate(phase_audit.manifest())]
    rows = phase.render(work, "fresh", cases)
    result = dict(winner=winner, rows=rows, scores=t.summarize(rows, baseline="d2"))
    result["quality"] = phase.rating(work, "fresh", rows, range(len(rows)))
    result["audit"] = phase_audit.summarize(result)
    print("Confirmation", result["audit"]["combined"]["values"], flush=True)
    return result


def repeat(work, winner, other):
    t.check(work / "cache")
    sets = t.previous(work / "cache")
    names = list(dict.fromkeys([winner, other]))
    cases = []
    for split in sets.values():
        for i, row in enumerate(split):
            row["names"] = names + (["base"] if i in (0, len(split)//2, len(split)-1) else [])
            cases.append(row)
    phase.render(work, "regression", cases)
    return dict(winner=winner, comparators=names, scores={k: t.summarize(r) for k, r in sets.items()},
                costs={n: phase.lab.cost(cases, n) for n in [*names, "base"]}, rows=cases)


def main(work, stage):
    if stage not in ("confirm", "repeat"):
        raise ValueError("Unknown confirmation stage")
    phase.verify(work)
    manifest = t.load(t.HERE, "phase-selection")
    winner = lock(work, manifest)
    t.quality96.prefetch(work, reference=stage == "confirm")
    if stage == "confirm":
        data = confirm(work, winner)
    else:
        data = repeat(work, winner, manifest["comparison"])
    phase.save(work, stage, data)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
