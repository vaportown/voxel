"""Track sibilant choices after the same diphthong, with and without a stop."""
import json
from pathlib import Path
import re

if __package__:
    from . import bar_audit, listening
else:
    import bar_audit, listening

CARRIERS = ("try", "type", "write")


def cases(names):
    panel = json.loads(Path(__file__).with_name("jet-lines.json").read_bytes())
    frames, pairs = panel["frames"], panel["pairs"]
    if (not names or len(names) != len(set(names)) or len(frames) != 8
            or len(set(frames)) != 8 or len(pairs) != 8
            or len(set(word for pair in pairs for word in pair)) != 16):
        raise ValueError("Expected eight matched sibilant contrasts and distinct voices")
    rows = []
    for frame, (s, z) in zip(frames, pairs, strict=True):
        if (not re.fullmatch(r"[A-Z][a-z]*(?: [a-z]+)* @ _(\s[a-z]+)*[.?]", frame)
                or not re.fullmatch("s[a-z]+", s) or not re.fullmatch("z[a-z]+", z)):
            raise ValueError("Expected a carrier and one /s/ and /z/ word in each frame")
        for context in CARRIERS:
            text = frame.replace("@", context)
            for target, foil, voice in ((s, z, "unvoiced"), (z, s, "voiced")):
                rows.append(dict(set="listening", index=len(rows), pair=len(rows)//2,
                                 text=text.replace("_", target), foil=text.replace("_", foil),
                                 context=context, target=target, voicing=voice, names=list(names)))
    return rows


def summarize(rows, names):
    listening.validate_rows(rows, names, cases(names))
    result = dict(combined=bar_audit.block(rows, names))
    for tag in CARRIERS:
        subset = [row for row in rows if row["context"] == tag]
        result[tag] = bar_audit.block(subset, names)
    return result
