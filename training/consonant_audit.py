"""Secondary transcript scores. Dictionary consonants are a proxy for lexical errors."""
from hashlib import sha256
from pathlib import Path
import re
from sys import intern

if __package__:
    from .recognize import distance
else:
    from recognize import distance


CMUDICT = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
# Freeze the same limited choices as rescore.py, plus their common plurals.
# Keep homophones, contractions, and possessives distinct for word scoring.
SPELLINGS = {
    "neighbour": "neighbor", "neighbours": "neighbors", "neighbourhood": "neighborhood",
    "neighbourhoods": "neighborhoods", "colour": "color", "colours": "colors",
    "favourite": "favorite", "favourites": "favorites", "centre": "center", "centres": "centers",
    "theatre": "theater", "theatres": "theaters", "metre": "meter", "metres": "meters",
    "grey": "gray", "travelling": "traveling", "flavour": "flavor", "flavours": "flavors",
    "flavourists": "flavorists",
}
SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def load(path):
    """Use the unnumbered CMUdict entry. Only vowels carry stress digits."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != CMUDICT:
        raise ValueError("Unexpected pronunciation dictionary")
    dictionary = {}
    for line in raw.decode("utf8").splitlines():
        word, *phones = line.partition("#")[0].split()
        if not word.endswith(")"):
            dictionary[word] = tuple(intern(p) for p in phones if not p[-1].isdigit())
    return dictionary


def _words(text):
    if not isinstance(text, str):
        raise ValueError("Expected a transcript string")
    text = text.lower().replace("’", "'").replace("‘", "'")
    for word in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text):
        # Expand unambiguous small cardinals only. Keep codes such as 007 intact.
        if re.fullmatch(r"0|[1-9][0-9]?", word):
            n = int(word)
            if n < 20:
                yield SMALL[n]
            else:
                yield TENS[n // 10 - 2]
                if n % 10:
                    yield SMALL[n % 10]
        else:
            yield SPELLINGS.get(word, word)


def measure(text, heard, dictionary):
    """Compare whole-utterance consonant sequences, without word boundary markers."""
    reference, hypothesis = list(_words(text)), list(_words(heard))
    if not reference or any(w not in dictionary for w in reference):
        raise ValueError("Expected known reference words")
    expected = [phone for word in reference for phone in dictionary[word]]
    # A known vowel-only word contributes zero consonants. Each unknown
    # hypothesis word contributes one symbol that can never match a reference.
    actual = [phone for word in hypothesis for phone in dictionary.get(word, (None,))]
    return dict(phones=len(expected), edits=distance(expected, actual), unknown=actual.count(None),
                words=len(reference), normalized=distance(reference, hypothesis))
