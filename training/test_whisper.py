import json
from pathlib import Path
import unittest

from training.whisper_check import normalize


class WhisperCheckTest(unittest.TestCase):
    def test_english_word_boundaries(self):
        self.assertEqual(normalize("  We’re   meeting,\noutside? "), "we're meeting outside")
        self.assertEqual(normalize("‘My daughter's’ birthday."), "my daughter's birthday")
        self.assertEqual(normalize("One-two... three."), "one two three")
        self.assertEqual(normalize("..."), "")

    def test_normalization_matches_the_ctc_reference_text(self):
        rows = json.loads(Path(__file__).with_name("conversation.json").read_text())
        for row in rows:
            text = row["text"]
            self.assertEqual(normalize(text), text[:-1].lower())
