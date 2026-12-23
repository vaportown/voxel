import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from . import delivery


class DeliveryTests(unittest.TestCase):
    def test_select_by_word_edits_then_character_edits(self):
        scores = {e: {n: {"word_edits": 2, "character_edits": 6}
                      for n in ["baseline", *delivery.MIXES]} for e in delivery.ENGINES}
        scores["ctc"]["pitch"]["word_edits"] = 3
        scores["ctc"]["pitch"]["character_edits"] = 0
        scores["whisper"]["timing"]["character_edits"] = 5
        self.assertEqual(delivery.select(scores), "timing")
        scores["whisper"]["full"]["word_edits"] = 1
        self.assertEqual(delivery.select(scores), "full")

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_shared_knots_and_smooth_interpolation(self):
        import numpy as np
        x = np.array([[1., 0.], [0., 1.]])
        # First syllable has knots [0, 2, 4], second has [6, 7, 8].
        weights = np.array([0, 6, 2, 7, 4, 8])
        spans = np.array([[0, 0, 1, 1], [1, 1, 2, 2]])
        times = np.array([0, .125, .5, .75, 1, 1.5, 2])
        y = delivery.design(x, spans, times) @ weights
        np.testing.assert_allclose(y, [0, .3125, 2, 3.5, 5, 7, 8])

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_reject_holdout_before_opening_pcm(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            delivery.save(work, "manifest", [{"split": "train"}]*239 + [{"split": "test"}])
            with self.assertRaisesRegex(ValueError, "training"):
                delivery.fit(work)
