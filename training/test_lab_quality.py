from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import lab_quality as quality


def prompts():
    groups = json.loads(Path(__file__).with_name("lab-lines.json").read_bytes())
    voices = dict.fromkeys(["classic", "incumbent", "base", "teacher", "w26"])
    return [dict(text=text, heard=voices) for lines in groups.values() for text in lines]


class SpeechQuality(unittest.TestCase):
    def test_balanced_subset_preserves_render_indices(self):
        rows = prompts()[::-1]
        subset = list(quality.selected(rows))
        self.assertEqual(len(subset), 24)
        self.assertEqual(set(Counter(r[2] for r in subset).values()), {2})
        self.assertEqual([i for i, *_ in subset], [i for i in range(48) if i % 4 >= 2])
        with self.assertRaises(ValueError):
            list(quality.selected(rows[:-1] + [rows[0]]))

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_raw_levels_and_native_pitch(self):
        import numpy as np
        samples = .5 * np.sin(2 * np.pi * 200 * np.arange(12000) / 24000)
        wave = quality.wave16(samples)
        self.assertEqual((wave.shape, wave.dtype), ((1, 8000), np.dtype("float32")))
        self.assertAlmostEqual(float(np.max(wave)), .5, places=2)
        metrics = quality.dynamics(samples)
        self.assertAlmostEqual(metrics["rmsDb"], -9.03, places=2)
        self.assertLess(metrics["pitchSpanSemitones"], .1)
        self.assertEqual(metrics["pitchJumpFraction"], 0)
        for value in (0, float("nan")):
            with self.assertRaises(ValueError):
                quality.wave16(np.full(4000, value))

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_all_voices_and_degradation_check_without_inference(self):
        import numpy as np
        rows = prompts()
        signal = (.25 * np.sin(2 * np.pi * np.arange(4800) / 120)).astype("<f4")
        with TemporaryDirectory() as directory:
            work = Path(directory)
            for i, _, _, names in quality.selected(rows):
                for name in names:
                    signal.tofile(work / f"fresh-{i}-{name}.f32")
            report = quality.evaluate(work, rows, lambda x: float(-np.std(np.diff(x))))
            json.dumps(report, allow_nan=False)
            self.assertEqual(set(report["summary"]), set(rows[0]["heard"]))
            self.assertEqual(report["calibration"]["degradedLower"], 24)
            self.assertEqual(report["calibration"]["maxRepeatDifference"], 0)
