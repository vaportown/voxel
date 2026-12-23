from hashlib import sha256
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from . import consonant_audit as audit


class ConsonantAudit(unittest.TestCase):
    def test_dictionary_pin_first_pronunciation_and_affricates(self):
        raw = b"a AH0\nchair CH EH1 R # sample\nchair(2) SH EH1 R\n"
        with patch.object(Path, "read_bytes", return_value=raw):
            with self.assertRaisesRegex(ValueError, "dictionary"):
                audit.load("cmudict.dict")
            with patch.object(audit, "CMUDICT", sha256(raw).hexdigest()):
                self.assertEqual(audit.load("cmudict.dict"), {"a": (), "chair": ("CH", "R")})

    def test_consonants_cross_boundaries_and_ignore_vowels(self):
        dictionary = {"ice": ("S",), "cream": ("K", "R", "M"), "i": (),
                      "scream": ("S", "K", "R", "M"), "scram": ("S", "K", "R", "M")}
        for heard in ("I scream", "I scram"):
            self.assertEqual(audit.measure("Ice cream.", heard, dictionary),
                             dict(phones=4, edits=0, unknown=0, words=2, normalized=2))

    def test_unknowns_cannot_disappear_or_match(self):
        dictionary = {"a": (), "cat": ("K", "T"), "cap": ("K", "P")}
        for heard, edits, unknown, normalized in [
                ("A cap", 1, 0, 1), ("", 2, 0, 2), ("zzz cat zzz", 2, 2, 2),
                ("cat", 0, 0, 1), ("A zzz", 2, 1, 1)]:
            self.assertEqual(audit.measure("A cat.", heard, dictionary),
                             dict(phones=2, edits=edits, unknown=unknown, words=2, normalized=normalized))
        for bad in ("", "Unknown.", None):
            with self.assertRaises(ValueError):
                audit.measure(bad, "", dictionary)

    def test_conservative_spelling_and_cardinals(self):
        dictionary = {"twenty": ("T", "W", "N", "T"), "one": ("W", "N"), "gray": ("G", "R"),
                      "neighbors": ("N", "B", "Z"), "can't": ("K", "N", "T"), "go": ("G",),
                      "four": ("F", "R"), "for": ("F", "R")}
        result = audit.measure("Twenty-one gray neighbors can't go.", " 21, GREY\tneighbours can’t go! ", dictionary)
        self.assertEqual(result, dict(phones=15, edits=0, unknown=0, words=6, normalized=0))
        self.assertEqual(audit.measure("Four.", "for", dictionary)["normalized"], 1)
        self.assertEqual(audit.measure("Four.", "04", dictionary)["unknown"], 1)
        self.assertEqual(audit.measure("Four.", "4", dictionary)["normalized"], 0)

    @unittest.skipUnless(os.environ.get("CMUDICT"), "Pinned pronunciation dictionary")
    def test_all_reference_words_in_fresh_panels(self):
        dictionary = audit.load(os.environ["CMUDICT"])
        for panel in ("retain", "protect"):
            groups = json.loads(Path(__file__).with_name(panel + "-lines.json").read_bytes())
            for rows in groups.values():
                for text in rows:
                    result = audit.measure(text, text, dictionary)
                    self.assertGreater(result["phones"], 0)
                    self.assertEqual(result["words"], len(text.split()))
                    self.assertEqual(result["unknown"] + result["edits"] + result["normalized"], 0)
