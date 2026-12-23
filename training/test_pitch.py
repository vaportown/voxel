import unittest

from training.pitch import track

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Needs the training NumPy dependency")
class PitchTest(unittest.TestCase):
    def test_frame_centres_and_registers(self):
        t = np.arange(4800) / 24000
        for hz in (105, 174.6, 229.7, 370):
            samples = 0.1 * np.sin(2 * np.pi * hz * t)
            times, pitch = track(samples.astype("f4"))
            np.testing.assert_allclose(times, np.arange(2, 19) / 100)
            np.testing.assert_allclose(pitch, hz, atol=0.5)

    def test_stronger_second_harmonic_and_missing_fundamental(self):
        phase = np.arange(4800) * (2 * np.pi * 143.2 / 24000)
        for partial in (1, 3):
            samples = 0.2 * np.sin(2 * phase) + 0.04 * np.sin(partial * phase)
            _, pitch = track(samples.astype("f4"))
            self.assertGreater(len(pitch), 14)
            np.testing.assert_allclose(pitch, 143.2, atol=0.5)

    def test_silence_and_noise_do_not_fill_gaps(self):
        t = np.arange(4800) / 24000
        tone = 0.2 * np.sin(2 * np.pi * 192 * t)
        noise = np.random.default_rng(9).normal(0, 0.04, len(t))
        samples = np.concatenate([np.zeros_like(t), tone, noise, tone])
        times, pitch = track(samples.astype("f4"))
        self.assertTrue(np.all(np.diff(times) > 0))
        self.assertFalse(np.any((times < 0.18) | ((times > 0.42) & (times < 0.58))))
        self.assertTrue(np.any(times < 0.4) and np.any(times > 0.6))
        np.testing.assert_allclose(pitch[(times > 0.23) & (times < 0.37)], 192, atol=0.5)

    def test_short_quiet_and_invalid_inputs(self):
        for samples in ([], np.ones(959), np.zeros(1200), np.ones(2400)):
            times, pitch = track(samples)
            self.assertEqual((times.size, pitch.size), (0, 0))
        for samples in (np.zeros((2, 960)), [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                track(samples)
