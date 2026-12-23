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

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_third_offsets_and_directional_pitch_counts(self):
        import numpy as np
        f = np.array([450.])
        t = np.arange(960) / 24000
        wave = np.sin(2*np.pi*450*t)
        measure = lambda x: song.third_energy(x, np.array([.02]), f)[0]
        self.assertLess(measure(wave), -40)
        self.assertAlmostEqual(measure(wave + np.sin(2*np.pi*150*t)), -3.01, delta=.1)
        names = [song.BASE, "thirds"]
        row = dict(targets=[450]*5, tracks={n: [225, 150, 900, 450, 0] for n in names},
                   oddHalfDb={n: [-24]*5 for n in names}, thirdDb={n: [-18]*5 for n in names},
                   audio={n: dict(sustainDb=-20, peak=0.7, rail=0, samples=2400) for n in names})
        info = song.statistics([row], names)["thirds"]
        self.assertEqual((info["half"], info["third"], info["gross"]), (1, 1, 3))
