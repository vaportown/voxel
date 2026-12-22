import unittest

import numpy as np

from .sweep import VARIANTS, WIDTHS, examples, load_tunes, metrics, predict, train


class SweepTest(unittest.TestCase):
    def test_future_cannot_change_features(self):
        tune = load_tunes()["train"][0]
        changed = dict(tune, degrees=tune["degrees"][:3] + [6], beats=tune["beats"][:3] + [3])
        for variant in VARIANTS:
            np.testing.assert_array_equal(examples(tune, [60], variant)[0],
                                          examples(changed, [60], variant)[0])

    def test_perfect_and_repeat(self):
        tune = {"degrees": [0, 1, 2, 2, 3]}
        self.assertEqual(metrics(tune, [0, 1])["exact"], 1)
        self.assertEqual(metrics(tune, [0, 0])["changes"], 0)
        self.assertEqual(metrics(tune, [0, 0])["semitones"], 0.5)

    def test_train_and_replay_constant(self):
        x = np.ones((3, 12), "f")
        y = np.array([-1, -1, -1])
        params = train(x, y, WIDTHS[0], 17)
        self.assertEqual(sum(p.size for p in params), 99)
        np.testing.assert_array_equal(predict(x, params), y)
