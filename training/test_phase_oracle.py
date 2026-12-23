import unittest

from .phase_oracle import retention


class Oracle(unittest.TestCase):
    def test_dropped_pitch_and_octaves_cost_a_frame(self):
        def grid(*hz):
            return dict(start=.02, step=.005, hz=hz)
        ref = grid(0, 200, 200, 200, 200)
        take = grid(190, 200, 0, 100, 204)
        self.assertEqual(retention(ref, take), dict(referenceVoiced=4, retainedVoicing=3,
                                                    withinSemitone=2))
        with self.assertRaises(ValueError):
            retention(ref, grid(200))
        with self.assertRaises(ValueError):
            retention(ref, dict(take, start=.025))
        with self.assertRaises(ValueError):
            retention(grid(0), grid(0))
