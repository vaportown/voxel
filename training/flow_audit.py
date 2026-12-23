"""Score open transcription and exact word retention on the fresh flow panel."""

if __package__:
    from . import clarity_audit as clarity, word_audit
else:
    import clarity_audit as clarity, word_audit

CONTROLS = ("sm2", "teacher")
SETS = ("ordinary", "voiced", "aspirated")


def _panel(family):
    return word_audit._panel(family + "-lines.json", SETS)


def manifest(family="flow"):
    return _panel(family)[0]


def summarize(report, family="flow"):
    prompts, targets = _panel(family)
    return clarity.summarize_panel(report, prompts, targets, SETS, CONTROLS)


SHARED = ("cy0", "ft2", "fx0", *CONTROLS)


def shared_summary(report):
    """Compare three fixed trials to the same control with the same paired draws."""
    if report["winner"] != SHARED[0]:
        raise ValueError("Expected the primary periodicity trial")
    prompts, labels = _panel("dispersion")
    primary = clarity.summarize_panel(report, prompts, labels, SETS, SHARED[1:])
    for trial in SHARED[1:3]:
        other = tuple(n for n in SHARED if n != trial)
        result = clarity.summarize_panel(dict(report, winner=trial), prompts, labels, SETS, other)
        for group in (*SETS, "combined"):
            primary[group].setdefault("secondary", {})[trial] = result[group]["paired"][CONTROLS[0]]
    return primary


def consensus(report, family):
    """Find exact-word misses shared by both decoders on teacher-readable targets."""
    if family not in ("flow", "cycle"):
        raise ValueError("Expected a flow or cycle panel")
    summarize(report, family)  # Validate the complete panel before filtering.
    prompts, targets = _panel(family)
    names = (CONTROLS[0], report["winner"])
    groups = {g: dict(total=0, eligible=0,
                      voices={n: dict(both=0, one=0, missed=[]) for n in names}) for g in SETS}
    for row, (group, _), word in zip(report["rows"], prompts, targets, strict=True):
        def count(voice):
            return sum(word in row["heard"][voice][e].lower().split() for e in ("ctc", "whisper"))

        block = groups[group]
        block["total"] += 1
        if count("teacher") != 2:
            continue
        block["eligible"] += 1
        for name, scores in block["voices"].items():
            hits = count(name)
            if hits:
                scores["both" if hits == 2 else "one"] += 1
            else:
                scores["missed"].append(word)
    return groups


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys

    family, path = sys.argv[1:]
    print(json.dumps(consensus(json.loads(Path(path).read_bytes()), family), indent=2))
