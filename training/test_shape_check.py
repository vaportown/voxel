from importlib.util import find_spec
import unittest

from . import shape_check, shape_select


class Confirmation(unittest.TestCase):
    def test_reject_partial_comparison(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            shape_select.lock(None, "1", ["duel"])

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_edges(self):
        import numpy as np
        with self.assertRaises(ValueError):
            shape_check.equal_edges(np.zeros(24000))
        tone = np.ones(2400, dtype=np.float32)
        take = np.concatenate([tone, np.zeros_like(tone), tone])
        a = shape_check.equal_edges(np.pad(take, (4800, 1440)))
        b = shape_check.equal_edges(np.pad(take * .25, (720, 7200)))
        np.testing.assert_allclose(a, b)
        self.assertFalse(a[:3600].any() or a[-3600:].any())
        self.assertTrue(a.max() > 0)
        self.assertFalse(a[len(a)//2])
