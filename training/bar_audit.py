"""Describe fricative voicing errors after vowels and stops on a fixed panel."""

from pathlib import Path
from statistics import fmean

if __package__:
    from . import listening
else:
    import listening


GROUPS = ("sz", "fv", "th")
CONTEXTS = ("vowel", "stop")


def cases(names):
    rows = listening.paired_cases(names, Path(__file__).with_name("bar-lines.json"),
                                  GROUPS, repeat_targets=True)
    for row in rows:
        # The CMUdict test verifies the initial phones and the preceding boundaries.
        word, group = row["target"], row["group"]
        onset = word if group == "th" else word[0]
        unvoiced, voiced = ("thigh", "thy") if group == "th" else group
        if onset not in (unvoiced, voiced):
            raise ValueError("Unexpected fricative target")
        row["voicing"] = "voiced" if onset == voiced else "unvoiced"
        row["context"] = CONTEXTS[row["pair"] % 2]
        if row["context"] == "stop" and rows[row["index"] - 2]["target"] != word:
            raise ValueError("Expected the same targets after a vowel and a stop")
    if any(a["voicing"] == b["voicing"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("Expected opposite voicing in each pair")
    return rows


def _choices(measures):
    margins = [m for m, _ in measures]
    return dict(choices=sum(m > 0 for m in margins), choiceTies=margins.count(0),
                meanMargin=fmean(margins),
                hits={e: sum(hit[e] for _, hit in measures) for e in listening.ENGINES})


def _block(rows, names):
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    words = {frozenset((a["target"], b["target"])) for a, b in pairs}
    values = {}
    for name in names:
        scored = [listening.measure(r, name) for r in rows]
        margins = [(a[0], b[0]) for a, b in zip(scored[::2], scored[1::2], strict=True)]
        directions = {v: _choices([s for r, s in zip(rows, scored, strict=True) if r["voicing"] == v])
                      for v in ("unvoiced", "voiced")}
        values[name] = dict(matched=sum(a + b > 0 for a, b in margins),
                            ties=sum(a + b == 0 for a, b in margins),
                            both=sum(a > 0 and b > 0 for a, b in margins),
                            **_choices(scored), **directions)
    return dict(pairs=len(pairs), lexicalPairs=len(words), sentences=len(rows), values=values)


def summarize(rows, names):
    """Positive meanMargin favors the target. Repeated words preclude independent draws."""
    listening.validate_rows(rows, names, cases(names))

    def contexts(group):
        return {key: _block([r for r in group if r["context"] == key], names) for key in CONTEXTS}

    report = dict(challenger=names[0], combined=_block(rows, names), **contexts(rows))
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        report[group] = {**_block(subset, names), **contexts(subset)}
    return report
