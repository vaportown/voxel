from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import unittest

from . import phase_conv as conv


@unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
class TemporalModel(unittest.TestCase):
    def test_complete_runs_and_isolated_derivatives(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(16)
        ids = conv.runs(torch.tensor([True, False, False, True, True, True, True, False]))
        self.assertEqual(ids.tolist(), [0, 0, 1, 2, 2, 2, 2, 2, 3])
        batches = list(conv.batches(ids, 2))
        self.assertEqual(torch.cat(batches).sort().values.tolist(), list(range(9)))
        for run in range(4):
            expected = torch.where(ids == run)[0]
            self.assertTrue(any(torch.equal(i[ids[i] == run], expected) for i in batches))
        delta = ids[:, None].float().expand(-1, 40)
        # A constant error within each run has no motion or contrast loss.
        value = conv.objective(delta, torch.zeros_like(delta), ids, torch.zeros(9))
        self.assertEqual(value.item(), 0)
        net = conv.model()
        x = torch.randn(9, 416)
        predicted = conv.predict(net, x, ids)
        for i in batches:
            isolated = conv.predict(net, x[i], ids[i])
            torch.testing.assert_close(predicted[i], isolated)
        loss = conv.objective(predicted, delta, ids, torch.ones(9))
        loss.backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)

    def test_js_parity_through_short_and_long_gaps(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(515)
        net = conv.model()
        x = torch.randn(39, 376)
        base = torch.randn(39, 40).clamp(-2.5, 3)
        links = torch.ones(38, dtype=torch.bool)
        links[[16, 17]] = False
        ids = conv.runs(links)
        expected = conv.predict(net, torch.cat((x, base), 1), ids)
        # The middle run is a singleton, shorter than any wide tap.
        isolated = conv.predict(net, torch.cat((x[:17], base[:17]), 1), ids[:17])
        torch.testing.assert_close(expected[:17], isolated)
        data = dict(model=conv.serialize(net), x=x.tolist(), db=(20 * base - 60).tolist())
        script = """
            import { readFileSync } from "node:fs";
            import { predictDilated } from "./phase-conv.mjs";
            const { model, x, db } = JSON.parse(readFileSync(0, "utf8"));
            const infer = predictDilated(model);
            for (const at of [18, 17, 17, 17, 0]) {
              x.splice(at, 0, null);
              db.splice(at, 0, Array(40).fill(-120));
            }
            const rows = db.map(r => Float32Array.from(r));
            const results = [0, 1.25].map(gain => infer(x, rows, gain).map(r => [...r]));
            console.log(JSON.stringify(results));
        """
        raw = subprocess.check_output(["node", "--input-type=module", "-e", script],
                                      cwd=Path(__file__).parent, input=json.dumps(data), text=True)
        for gain, actual in zip((0, 1.25), json.loads(raw), strict=True):
            for at in (0, 17, 17, 17, 18):
                self.assertEqual(actual.pop(at), [-120] * 40)
            target = (base + gain * expected).clamp(-2.5, 3)
            torch.testing.assert_close(torch.tensor(actual), 20 * target - 60, rtol=0, atol=.0001)
