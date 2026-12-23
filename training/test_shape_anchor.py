from importlib.util import find_spec
import unittest

from . import shape_anchor as anchor


class Anchor(unittest.TestCase):
    def test_pitch_counts_follow_the_selected_voices(self):
        rows = [dict(targets=[300, 300], tracks={n: [150, 100] for n in anchor.NAMES})]
        stats = anchor.melody.directional({n: {} for n in anchor.NAMES}, rows)
        for voice in anchor.NAMES:
            self.assertEqual(stats[voice], dict(half=1, third=1))

    def test_digest_detects_transcript_changes(self):
        row = dict(text="Sample.", pitch=53, ms=270, heard={"upper": {"ctc": "sample", "whisper": ""}})
        original = anchor.digest([row])
        row["heard"]["upper"]["whisper"] = "sample"
        self.assertNotEqual(original, anchor.digest([row]))

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_local_estimate_is_independent_of_clock(self):
        import numpy as np
        wave = np.sin(2*np.pi*200*np.arange(2400)/24000)
        a = anchor.local(wave, [.05], [400.])
        b = anchor.local(wave, [.05], [200.])
        self.assertEqual(a["hz"], b["hz"])
        self.assertAlmostEqual(a["hz"][0], 200, delta=1)
        np.testing.assert_allclose(a["similarity"], [[-1, 1, -1]], atol=1e-6)
