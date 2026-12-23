"""Secondary transcript diagnostics. Word pairs do not detect acoustic boundaries."""
from collections import Counter
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

if __package__:
    from . import consonant_audit as lex
    from .recognize import distance
else:
    import consonant_audit as lex
    from recognize import distance


def _dictionary(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != lex.CMUDICT:
        raise ValueError("Unexpected pronunciation dictionary")
    vowels = {}
    for line in raw.decode("utf8").splitlines():
        word, *phones = line.partition("#")[0].split()
        if not word.endswith(")"):
            vowels[word] = tuple(p[:-1] for p in phones if p[-1].isdigit())
    return vowels


def measure(rows, names, dictionary_path):
    """Count unstressed vowel edits and sentence-clipped lexical matches per voice."""
    if len(rows) not in (48, 96) or not names or len(set(names)) != len(names):
        raise ValueError("Expected one or two complete panels and distinct voices")
    vowels = _dictionary(dictionary_path)
    diphthongs = {"AW", "AY", "EY", "OW", "OY"}
    result = {e: {n: dict(unknown=0, vowels=dict(edits=0, count=0), bigrams=dict(missing=0, count=0),
                          diphthongWords=dict(matched=0, count=0)) for n in names} for e in ("ctc", "whisper")}
    for i, row in enumerate(rows):
        if row["index"] != i % 48 or row["set"] != ("ordinary" if i % 48 < 24 else "transitions"):
            raise ValueError("Unexpected panel order")
        ref = list(lex._words(row["text"]))
        if not ref or any(w not in vowels for w in ref):
            raise ValueError("Expected known reference words")
        expected = [v for w in ref for v in vowels[w]]
        pairs = Counter(pairwise(ref))
        targets = Counter(w for w in ref if diphthongs.intersection(vowels[w]))
        for engine, voices in result.items():
            for name, stats in voices.items():
                words = list(lex._words(row["heard"][name][engine]))
                # No reference phone can match an unknown transcript word.
                actual = [v for w in words for v in vowels.get(w, (None,))]
                stats["unknown"] += actual.count(None)
                stats["vowels"]["count"] += len(expected)
                stats["vowels"]["edits"] += distance(expected, actual)
                stats["bigrams"]["count"] += pairs.total()
                stats["bigrams"]["missing"] += (pairs - Counter(pairwise(words))).total()
                stats["diphthongWords"]["count"] += targets.total()
                stats["diphthongWords"]["matched"] += (targets & Counter(words)).total()
    return result
