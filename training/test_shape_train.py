from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import phase_fit, shape_train as train


class Inputs(unittest.TestCase):
    def test_reject_changed_parent_before_fit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "prior").mkdir()
            (root / "prior/w12.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "w12"):
                train.verify(root)


@unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
class Dynamic(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(30)

    def test_signed_peak_loss_discourages_flattening(self):
        import torch
        target = torch.tensor([[.5, -.5]])
        flat = train.detail(.5 * target, target)
        overshoot = train.detail(1.5 * target, target)
        self.assertGreater(flat.item(), overshoot.item())
        self.assertEqual(train.detail(target, target).item(), 0)
        self.assertTrue(torch.equal(train.detail(target, 0 * target),
                                    train.detail(-target, 0 * target)))

    def test_motion_is_isolated_and_emphasizes_voicing_and_bursts(self):
        import torch
        x = torch.zeros(4, 40)
        y = x.clone()
        y[2:] = .6
        groups = torch.tensor([0, 0, 1, 1])
        same = torch.zeros(4, dtype=torch.long)
        voiced = torch.tensor([False, False, True, True])
        unvoiced = torch.zeros(4, dtype=torch.bool)
        burst = torch.tensor([0, 0, 4, 0])
        separated = train.objective(x, y, groups, same, voiced)
        # Every error is constant within each run. Neither the 10 ms nor
        # the 30 ms loss can use the jump between runs.
        point = torch.nn.functional.smooth_l1_loss(x, y, beta=.12)
        torch.testing.assert_close(separated, point)
        plain = train.objective(x, y, same, same, unvoiced)
        self.assertGreater(plain.item(), separated.item())
        self.assertGreater(train.objective(x, y, same, same, voiced).item(), plain.item())
        self.assertGreater(train.objective(x, y, same, burst, voiced).item(), plain.item())

    def test_saved_context_is_exact_and_has_finite_gradients(self):
        import torch
        original = phase_fit.model()
        saved = phase_fit.serialize(original)
        net = train.restore(saved)
        x = torch.randn(7, phase_fit.WIDTH)
        torch.testing.assert_close(original(x), net(x), rtol=0, atol=0)
        ids = torch.tensor([0, 0, 0, 1, 2, 2, 2])
        kinds = torch.tensor([0, 1, 2, 3, 4, 0, 1])
        loss = train.objective(net(x), torch.randn(7, 40), ids, kinds, kinds < 2)
        loss.backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        saved["lags"] = [1, 3]
        with self.assertRaises(ValueError):
            train.restore(saved)
