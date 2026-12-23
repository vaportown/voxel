from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import shape_broad as broad


class Parent(unittest.TestCase):
    def test_reject_unpinned_weights(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "out").mkdir()
            (root / "out/dynamic.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "dynamic"):
                broad.parent(root)


@unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
class Broad(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        self.bank = broad.analysis()

    def test_energy_and_shape_separate_under_a_gain_change(self):
        import torch
        bins, kernel, emphasis = self.bank
        self.assertAlmostEqual(bins.sum().item(), 427, places=3)
        torch.testing.assert_close(kernel.sum(0), torch.ones(40))
        self.assertLess(kernel[4, 4].item(), .4)
        self.assertGreater(kernel[30, 30].item(), .9)
        self.assertGreater(emphasis[12].item(), emphasis[35].item())
        x = torch.linspace(-1, 1, 40).reshape(1, 40)
        shape, level = broad.decompose(torch.cat((x, x + .5)), self.bank)
        torch.testing.assert_close(shape[0], shape[1])
        self.assertAlmostEqual(20 * (level[1] - level[0]).item(), 10, places=4)

    def test_burst_motion_stops_at_gaps_and_gradients_remain_finite(self):
        import torch
        target = torch.zeros(4, 40)
        target[2:] = .6
        predicted = torch.zeros_like(target, requires_grad=True)
        kind = torch.tensor([0, 1, 4, 2])
        separate = torch.tensor([0, 0, 1, 1])
        joined = torch.zeros_like(separate)
        def loss(groups):
            return broad.objective(predicted, target, groups, kind, self.bank)
        self.assertEqual(broad.objective(target, target, joined, kind, self.bank).item(), 0)
        torch.testing.assert_close(loss(separate), loss(torch.arange(4)))
        total = loss(joined)
        self.assertGreater(total.item(), loss(separate).item())
        total.backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertGreater(predicted.grad.abs().sum().item(), 0)
