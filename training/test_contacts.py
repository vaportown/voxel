import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import contacts


@unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
class ContactFit(unittest.TestCase):
    def test_expansion_preserves_the_starting_model(self):
        import torch
        torch.manual_seed(321)
        net = torch.nn.Sequential(torch.nn.Linear(12, 80), torch.nn.SiLU(),
                                   torch.nn.Linear(80, 64), torch.nn.SiLU(),
                                   torch.nn.Linear(64, 40))
        wide = contacts.expand(net, 76)
        x = torch.randn(45, 76)
        torch.testing.assert_close(wide(x), net(x[:, :12]))
        wide(x).square().sum().backward()
        self.assertGreater(wide[0].weight.grad[:, 12:].abs().sum().item(), 0)
        quantized, profile = contacts.quantize(wide)
        self.assertTrue(quantized(x).isfinite().all())
        self.assertEqual(json.loads(json.dumps(profile, allow_nan=False))["version"], 4)
        for layer in profile["layers"]:
            self.assertLessEqual(max(map(abs, layer["w"])), 127)

    def test_gaps_and_boundaries_do_not_contribute_deltas(self):
        import numpy as np
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            shape = dict(inputs=3, train=dict(rows=2, frames=5))
            data = np.zeros((5, 46), dtype="<f4")
            data[:, -3] = np.arange(5)
            data[:, -2] = [0, 0, 0, 1, 1]
            data[:, -1] = [10, 11, 13, 14, 15]
            data.tofile(work / "train.f32")
            *_, adjacent = contacts.rows(work, shape, "train")
            self.assertEqual(adjacent.tolist(), [True, False, False, True])
            data[3:, -2] = 2
            data.tofile(work / "train.f32")
            with self.assertRaisesRegex(ValueError, "misplaced"):
                contacts.rows(work, shape, "train")
