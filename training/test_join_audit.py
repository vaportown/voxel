from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

from . import join_audit as audit

RAW = b"go G OW1 # note\ngo(2) G AH0\nlow L OW0\ntwo T UW1\ngray G R EY1\n"


def panel():
    return [dict(index=i, set="ordinary" if i < 24 else "transitions", text="Go low go low.",
                 heard={"a": dict(ctc="go low", whisper="low go low go"),
                        "b": dict(ctc="go low go low go low", whisper="go unknown")}) for i in range(48)]


@patch.object(Path, "read_bytes", return_value=RAW)
@patch.object(audit.lex, "CMUDICT", sha256(RAW).hexdigest())
class JoinAudit(unittest.TestCase):
    def test_vowels_ignore_stress_and_bigram_matches_are_clipped(self, _):
        scores = audit.measure(panel(), ("a", "b"), "dictionary")
        self.assertEqual(scores["ctc"]["a"], dict(unknown=0, vowels=dict(count=192, edits=96),
                         bigrams=dict(count=144, missing=96), diphthongWords=dict(count=192, matched=96)))
        self.assertEqual(scores["whisper"]["a"]["vowels"]["edits"], 0)
        self.assertEqual(scores["whisper"]["a"]["bigrams"]["missing"], 48)
        self.assertEqual(scores["whisper"]["b"]["unknown"], 48)
        self.assertEqual(scores["whisper"]["b"]["vowels"]["edits"], 144)
        self.assertEqual(scores["ctc"]["b"]["diphthongWords"]["matched"], 192)

    def test_pooled_spelling_normalization_and_invalid_inputs(self, _):
        rows = panel() + panel()
        for r in rows:
            r.update(text="Two gray.", heard={"a": dict(ctc="2 grey", whisper="")})
        stats = audit.measure(rows, ("a",), "dictionary")
        self.assertEqual(stats["ctc"]["a"]["bigrams"], dict(count=96, missing=0))
        self.assertEqual(stats["whisper"]["a"]["vowels"], dict(count=192, edits=192))
        with patch.object(audit.lex, "CMUDICT", "invalid"), self.assertRaisesRegex(ValueError, "dictionary"):
            audit.measure(rows, ("a",), "dictionary")
        for bad in (rows[:-1], rows[::-1], [dict(rows[0], text="Unknown.")] + rows[1:]):
            with self.assertRaises(ValueError):
                audit.measure(bad, ("a",), "dictionary")
