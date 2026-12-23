from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import unittest

from . import phase_gru as gru, phase_fit


@unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
class Recurrent(unittest.TestCase):
    def test_javascript_matches_packed_torch_in_both_directions(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(24)
        net = gru.model().requires_grad_(False)
        x = torch.randn(36, 376)
        base = torch.randn(36, 40).clamp(-2.5, 3)
        linked = torch.ones(35, dtype=torch.bool)
        linked[[3, 4, 22]] = False
        features = phase_fit.context(x, base, linked)
        delta = torch.empty_like(base)
        for batch in gru.batches(linked, size=2):
            index, mask, _ = batch
            delta[index[mask]] = gru.predict(net, features, batch)[mask]
        data = dict(model=gru.serialize(net), x=x.tolist(), db=(base * 20 - 60).tolist())
        script = """
            import { readFileSync } from "node:fs";
            import { predictRecurrent } from "./phase-gru.mjs";
            const { model, x, db } = JSON.parse(readFileSync(0, "utf8"));
            for (const i of [23, 5, 4]) {
              x.splice(i, 0, null);
              db.splice(i, 0, Array(40).fill(-120));
            }
            const predicted = predictRecurrent(model)(x, db.map(r => Float32Array.from(r)), .8);
            console.log(JSON.stringify(predicted.map(r => [...r])));
        """
        output = subprocess.check_output(["node", "--input-type=module", "-e", script],
                                         cwd=Path(__file__).parent, input=json.dumps(data), text=True)
        actual = json.loads(output)
        for i in (4, 5, 23):
            self.assertEqual(actual.pop(i), [-120]*40)
        target = (base + .8 * delta).clamp(-2.5, 3)
        torch.testing.assert_close(torch.tensor(actual), 20*target-60, rtol=0, atol=.0001)

    def test_no_supervision_across_breaks_or_padding(self):
        import torch
        from torch.nn.functional import smooth_l1_loss
        batch, = gru.batches(torch.tensor([True, False, False, True, True]))
        index, mask, lengths = batch
        self.assertEqual(lengths.tolist(), [3, 2, 1])
        self.assertEqual(index[mask].tolist(), [3, 4, 5, 0, 1, 2])
        # Constant within runs, so all motion and slope penalties must be zero.
        target = torch.tensor([0., 0., 1., 2., 2., 2.])[:, None].expand(-1, 40)
        pred = torch.zeros_like(target[index])
        pred[~mask] = 100
        loss = gru.objective(pred.requires_grad_(), target, torch.ones(6), batch)
        torch.testing.assert_close(loss, smooth_l1_loss(torch.zeros_like(target), target, beta=.12))
        loss.backward()
        self.assertFalse(pred.grad[~mask].any())
