from importlib.util import find_spec
import unittest

from . import phase_song as song


class PhaseSong(unittest.TestCase):
    def test_selection_balances_both_decoders_and_penalizes_missing_pitch(self):
        scores = {n: {e: dict(word_edits=10, words=100) for e in ("ctc", "whisper")}
                  for n in song.CANDIDATES}
        stats = {n: dict(frames=100, voiced=100, gross=2) for n in song.CANDIDATES}
        self.assertEqual(song.select(scores, stats)["winner"], "upper")
        stats["upper"]["voiced"] = 96
        self.assertEqual(song.select(scores, stats)["winner"], "narrow")
        scores["narrow"]["whisper"]["word_edits"] = 15
        self.assertEqual(song.select(scores, stats)["winner"], "upper")
        stats["upper"]["gross"] = 99
        with self.assertRaises(ValueError):
            song.select(scores, stats)

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_unmatched_windows_count_toward_gross_errors(self):
        names = [song.BASE, "upper"]
        row = dict(targets=[440] * 3, tracks={song.BASE: [440, 220, 0], "upper": [440, 0, 440]},
                   oddHalfDb={n: [-20, -30, -40] for n in names},
                   audio={n: dict(sustainDb=-22) for n in names})
        baseline = song.statistics([row], names)[song.BASE]
        self.assertEqual((baseline["voiced"], baseline["gross"]), (2, 1))
        self.assertEqual((baseline["matched"]["frames"], baseline["matched"]["gross"]), (1, 0))
        self.assertEqual(baseline["medianOddHalfDb"], -30)
