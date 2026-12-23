"""Signal tests for restoring consonants after the optional speech decoder."""
from importlib.util import find_spec
import unittest

from . import protect as p


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class Protect(unittest.TestCase):
    def test_gate_timing_and_overlapping_fades(self):
        import numpy as np
        closure = (0, .020, "closure")
        burst = (.020, .030, "burst")
        hiss = (.035, .080, "fricative")
        mask = p.gate(2400, [closure, burst])
        self.assertFalse(mask[:385].any())  # 4 ms before the release
        self.assertAlmostEqual(mask[432], .5)
        self.assertTrue((mask[480:721] == 1).all())
        self.assertAlmostEqual(mask[864], .5)
        self.assertFalse(mask[1008:].any())  # 12 ms after the release
        np.testing.assert_array_equal(p.gate(2400, [closure, burst, hiss]),
                                      np.maximum(mask, p.gate(2400, [hiss])))

    def test_phase_and_band_selection(self):
        import numpy as np
        # Two bin-centered tones. Reverse both phases and double only the
        # high harmonic on the dry signal to distinguish all three modes.
        t = np.arange(2401) / p.RATE
        low = .05 * np.sin(2 * np.pi * 375 * t)
        high = .1 * np.sin(2 * np.pi * 4500 * t)
        source = (-low - 2*high).astype(np.float32)
        decoded = (low + high).astype(np.float32)
        expected = {"pr1": low - 2*high, "pr2": source, "pr3": low + 2*high}
        for mode, target in expected.items():
            events = [(.020, .080, "fricative")]
            np.testing.assert_allclose(p.restore(source, source, events, mode), source, atol=1e-7)
            out = p.restore(source, decoded, events, mode)
            np.testing.assert_allclose(out[480:1920], target[480:1920], atol=1e-4, err_msg=mode)

    def test_decoder_phase_mode_bounds_the_magnitude_change(self):
        import numpy as np
        tone = np.sin(2 * np.pi * 4500 * np.arange(2401) / p.RATE).astype(np.float32)
        decoded = .05 * tone
        for level, gain in ((0, .25), (.5, 4)):
            out = p.restore(level * tone, decoded, [(0, .1, "fricative")], "pr3")
            np.testing.assert_allclose(out[256:-256], gain * decoded[256:-256], atol=1e-6)

    def test_locality_and_untouched_inputs(self):
        import numpy as np
        dry, decoded = np.random.default_rng(38).uniform(-.9, .9, (2, 3600)).astype(np.float32)
        decoded[[0, -1]] = [-1, 1]
        original = dry.copy(), decoded.copy()
        for mode in p.MODES:
            for events in ([], [(.02, .04, "closure")]):
                out = p.restore(dry, decoded, events, mode)
                np.testing.assert_array_equal(out, decoded)
                self.assertFalse(np.shares_memory(out, decoded))
            out = p.restore(dry, decoded, [(.04, .05, "burst")], mode)
            self.assertEqual(out.dtype, np.float32)
            self.assertEqual(out.shape, decoded.shape)
            self.assertFalse(np.array_equal(out[960:1200], decoded[960:1200]))
            self.assertLessEqual(np.max(np.abs(out)), 1)
            np.testing.assert_array_equal(out[:865], decoded[:865])
            np.testing.assert_array_equal(out[1488:], decoded[1488:])
            np.testing.assert_array_equal(dry, original[0])
            np.testing.assert_array_equal(decoded, original[1])

    def test_silence_and_final_sample_on_aligned_and_partial_hops(self):
        import numpy as np
        for n in (480, 511, 512):
            events = [((n-1)/p.RATE, n/p.RATE, "burst")]
            silence = np.zeros(n, dtype=np.float32)
            impulse = silence.copy()
            impulse[-1] = .5
            for mode in p.MODES:
                np.testing.assert_array_equal(p.restore(silence, silence, events, mode), silence)
                out = p.restore(impulse, impulse * .5, events, mode)
                self.assertEqual(len(out), n)
                self.assertFalse(out[:-97].any())
                self.assertGreater(out[-1], .25)
                self.assertTrue(np.isfinite(out).all())

    def test_invalid_times_and_audio(self):
        import numpy as np
        x = np.zeros(2400, dtype=np.float32)
        for start, end, kind in ((-.01, .01, "burst"), (0, .1, "vowel"), (.02, .02, "closure"),
                                 (.04, .03, "burst"), (.08, .11, "burst"), (0, float("nan"), "burst")):
            with self.assertRaises(ValueError):
                p.restore(x, x, [(start, end, kind)])
        with self.assertRaises(ValueError):
            p.restore(x, x, [(0, .03, "closure"), (.02, .04, "burst")])
        for y in (x[:-1], np.full_like(x, np.nan), np.full_like(x, 1.1)):
            with self.assertRaises(ValueError):
                p.restore(x, y, [])
        for y in (x[:, None], x[:479]):
            with self.assertRaises(ValueError):
                p.restore(y, y, [])
        with self.assertRaises(ValueError):
            p.restore(x, x, [], "unknown")
