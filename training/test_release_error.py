from importlib.util import find_spec
import json
import math
import unittest

from .release_error import measure, RATE


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class ReleaseError(unittest.TestCase):
    def test_one_vote_per_event_including_short_and_boundary_events(self):
        import numpy as np
        dry = np.random.default_rng(37).normal(0, .08, RATE // 5).astype(np.float32)
        events = [[0, 1 / RATE, "burst"], [.02, .04, "closure"],
                  [.04, .058, "burst"], [.061, .2, "fricative"]]
        stats = measure(dry, {"dry": dry.copy(), "half": dry * .5}, events)
        json.dumps(stats, allow_nan=False)
        for kind, count in (("burst", 2), ("fricative", 1)):
            self.assertEqual(stats["dry"][kind], dict(count=count, sumDb=0.))
            self.assertEqual(stats["half"][kind]["count"], count)
            self.assertAlmostEqual(stats["half"][kind]["sumDb"], count * 20 * math.log10(2))

    def test_each_band_has_equal_weight_and_closures_do_not_count(self):
        import numpy as np
        t = np.arange(RATE // 5) / RATE
        events = [[0, .01, "closure"], [.02, .03, "burst"], [.11, .18, "fricative"]]
        for frequency in (3000, 5000, 7000, 11000, 1000, 11875):
            dry = (.1 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
            changed = dry.copy()
            changed[:RATE // 100] = 0.
            changed[RATE // 10:] *= .5
            error = measure(dry, {"vc1": changed}, events)["vc1"]
            self.assertEqual(error["burst"], dict(count=1, sumDb=0.))
            expected = 20 * math.log10(2) / 4 if 2000 < frequency < 11500 else 0.
            self.assertAlmostEqual(error["fricative"]["sumDb"], expected, places=5)

    def test_silence_floor_is_absolute_and_finite(self):
        import numpy as np
        dry = np.zeros(2400, dtype=np.float32)
        tone = (.1 * np.sin(2 * np.pi * 3000 * np.arange(len(dry)) / RATE)).astype(np.float32)
        stats = measure(dry, {"tiny": tone * 1e-6, "tone": tone}, [[.02, .08, "burst"]])
        self.assertEqual(stats["tiny"]["burst"], dict(count=1, sumDb=0.))
        self.assertEqual(stats["tone"]["fricative"], dict(count=0, sumDb=0.))
        self.assertAlmostEqual(stats["tone"]["burst"]["sumDb"], (90 + 10 * math.log10(.005)) / 4, places=5)
        self.assertEqual(measure(dry, {"vc1": tone}, [])["vc1"]["burst"]["count"], 0)

    def test_bad_waveforms_and_misaligned_events_are_rejected(self):
        import numpy as np
        dry = np.zeros(2400, dtype=np.float32)
        for x in (dry[:-1], dry.astype(float), dry[:, None], np.full_like(dry, np.nan)):
            with self.assertRaises(ValueError):
                measure(dry, {"vc1": x}, [])
        for events in ([[.02, .11, "burst"]], [[0, .01, "other"]],
                       [[0, .07, "closure"], [.06, .09, "burst"]]):
            with self.assertRaises(ValueError):
                measure(dry, {"vc1": dry}, events)
