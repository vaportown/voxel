import unittest

from training.conversation import intervals
from training.recognize import decode, distance


class ConversationTest(unittest.TestCase):
    def test_only_the_space_is_split_and_a_bare_vowel_has_no_coda(self):
        row = {"input": "mii a?", "segments": [
            {"edges": [0, 1, 2, 2]}, {"edges": [2, 2, 3, 3]}, {"edges": [4, 4, 5, 5]},
        ]}
        frames = [5, 3, 6, 2, 4, 6, 18, 4]
        parts = intervals(row, frames, 1)
        for part, expected in zip(parts, [[3, 6, 0], [0, 4, 0], [0, 8, 0]], strict=True):
            for seconds, count in zip(part, expected, strict=True):
                self.assertAlmostEqual(seconds, count * 0.025)
        with self.assertRaises(ValueError):
            intervals(row, frames[:-1], 1)

    def test_trailing_silence_is_trimmed_from_the_final_phone_only(self):
        row = {"input": "it.", "segments": [{"edges": [0, 0, 1, 2]}]}
        self.assertAlmostEqual(intervals(row, [3, 4, 12, 3, 6], 0.16)[0][-1], 0.06)
        self.assertAlmostEqual(intervals(row, [3, 4, 12, 3, 6], 0.01)[0][-1], 0.025)

    def test_ctc_collapses_repeats_before_removing_blanks(self):
        self.assertEqual(decode([5, 5, 0, 5, 4, 6, 6], {5: "A", 4: "|", 6: "B"}), "aa b")
        self.assertEqual(distance("sat", "cat"), 1)
        self.assertEqual(distance(["tea", "time"], ["tea"]), 1)
        self.assertEqual(distance("", "one"), 3)

    def test_interrupted_download_never_poisons_the_recognizer_cache(self):
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from training.teacher import asset

        def corrupt(cmd, **kwargs):
            Path(cmd[cmd.index("--output")+1]).write_bytes(b"part")

        with TemporaryDirectory() as directory, patch("training.teacher.subprocess.run", corrupt):
            pins = {"model": sha256(b"complete").hexdigest()}
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                asset(Path(directory), "model", pins=pins)
            self.assertEqual(list(Path(directory).iterdir()), [])
