from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.prosody_score import acoustic

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Needs the training NumPy dependency")
class ProsodyScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def take(self, name, ms, start, end, pad=0):
        hz = np.linspace(start, end, ms * 24)
        pcm = 0.12 * np.sin(2 * np.pi * np.cumsum(hz) / 24000)
        np.pad(pcm, (pad * 24, 240)).astype("<f4").tofile(self.work / name)

    def test_original_indices_trim_padding_and_equal_phrase_weight(self):
        rows = [{"split": s} for s in ("validation", "test", "test")]
        for i, duration, changed in [(1, 200, 300), (2, 500, 300)]:
            self.take(f"reference-{i}.f32", duration, 140, 140)
            self.take(f"take-{i}-baseline.f32", duration, 140, 140, pad=200)
            self.take(f"take-{i}-shift.f32", changed, 280, 280, pad=100)
        result = acoustic(self.work, rows, ["baseline", "shift"])
        self.assertEqual(result["baseline"], dict(duration_mae_ms=0, pitch_mae_st=0))
        self.assertEqual(result["shift"]["duration_mae_ms"], 150)
        self.assertLess(result["shift"]["pitch_mae_st"], 0.01)

    def test_pitch_direction_survives_time_normalization_and_centering(self):
        self.take("reference-0.f32", 300, 140, 210)
        self.take("take-0-rise.f32", 450, 180, 270)
        self.take("take-0-fall.f32", 450, 270, 180)
        result = acoustic(self.work, [{"split": "test"}], ["rise", "fall"])
        self.assertLess(result["rise"]["pitch_mae_st"], 0.2)
        self.assertGreater(result["fall"]["pitch_mae_st"], 2)

    def test_missing_pitch_cannot_silently_drop_a_test_phrase(self):
        self.take("reference-0.f32", 180, 220, 220)
        path = self.work / "take-0-baseline.f32"
        for samples in (np.zeros(2400), np.ones(240), np.array([np.nan])):
            samples.astype("<f4").tofile(path)
            with self.assertRaisesRegex(ValueError, path.name):
                acoustic(self.work, [{"split": "test"}], ["baseline"])
