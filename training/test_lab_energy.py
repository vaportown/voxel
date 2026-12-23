from importlib.util import find_spec
import json
import unittest

from .lab_energy import energy


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class HarmonicEnergy(unittest.TestCase):
    def test_matched_windows_and_octave_controls(self):
        import numpy as np
        # Four exactly abutting windows. The second harmonic alone belongs
        # to the harmonic sum even though the fundamental itself is absent.
        t = np.arange(960) / 24000
        tone = lambda hz: .4 * np.sin(2 * np.pi * hz * t)
        for hz in (175, 350, 700):
            wave = np.concatenate([tone(hz), tone(hz / 2), tone(2 * hz),
                                   tone(hz) + .5 * tone(hz / 2)]).astype("<f4")
            result = energy(wave, [.02, .06, .10, .14], [hz] * 4)
            json.dumps(result, allow_nan=False)
            for name, values in result.items():
                self.assertLess(values[0], -18, name)
                self.assertGreater(values[1], 18, name)
                self.assertAlmostEqual(values[3], -6.02, delta=.45, msg=name)
            self.assertLess(result["oddHalfDb"][2], -30)

    def test_silence_and_invalid_windows(self):
        import numpy as np
        audio = np.zeros(960)
        self.assertTrue(all(v == [0.] for v in energy(audio, [.02], [200]).values()))
        for centers, hz in (([0], [200]), ([.02], []), ([.02], [float("nan")])):
            with self.assertRaises(ValueError):
                energy(audio, centers, hz)
