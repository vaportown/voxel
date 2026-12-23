from importlib.util import find_spec
import unittest

from . import word_fit


class VowelCenters(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_centers_ignore_level_tilt_edges_and_sparse_classes(self):
        import torch
        x = torch.zeros(110, 376)
        x[:40, 81] = x[40:80, 82] = x[80:, 83] = 2
        x[:, 202:205] = 1
        x[:8, 202] = 0
        y = torch.zeros(110, 40, dtype=torch.float64)
        y[:40, 12:17] = .6
        y[40:, 5:10] = .6
        values = word_fit.templates(x, y)
        self.assertEqual(values["counts"], {"a": 32, "e": 40})
        self.assertGreater(values["shape"]["a"][14], 0)
        y[:8] = -99
        y[40:] += torch.arange(40, dtype=torch.float64) * .04 - 1.5
        shifted = word_fit.templates(x, y)
        for symbol in values["shape"]:
            self.assertTrue(torch.allclose(torch.tensor(values["shape"][symbol]),
                                           torch.tensor(shifted["shape"][symbol]), atol=1e-6))
        with self.assertRaises(ValueError):
            word_fit.templates(x[:40], y[:40])
