from collections import Counter
from importlib.util import find_spec
import json
import math
from pathlib import Path
import subprocess
import unittest

from . import lab_source as lab


class Source(unittest.TestCase):
    def test_grid(self):
        configs = lab.settings()
        self.assertEqual(Counter(c["family"] for c in configs.values()),
                         {"excitation": 8, "differentiable": 8, "spectrum": 8})
        self.assertEqual(len(set(map(json.dumps, configs.values()))), 24)

    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_amplitudes_receive_gradients_and_js_matches_spectral_targets(self):
        import torch
        torch.manual_seed(3)
        torch.set_num_threads(1)
        bins, analysis, interp, filters = lab.bank()
        basis = bins @ analysis
        leakage = interp @ (analysis / analysis.sum(0))
        base = torch.randn(5, 40) * 7 - 52
        net = torch.nn.Sequential(torch.nn.Linear(60, 32), torch.nn.SiLU(),
                                  torch.nn.Linear(32, len(bins)))
        correct = torch.nn.Linear(60, 40)
        x = torch.randn(5, 376)
        cues = torch.cat(((base + 60) / 20, x[:, 312:332]), dim=1)
        gains, db, delta = lab.reconstruct(net, correct, cues, base, basis)
        (db.mean() + delta.mean()).backward()
        for layer in (net[0], net[2], correct):
            grad = layer.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        with torch.no_grad():
            scores = [lab.loss(c, base, base + 1, gains, delta, bins, analysis, interp, leakage)
                      for c in lab.settings().values()]
            self.assertTrue(all(math.isfinite(v) for v in scores))
            self.assertEqual(scores[0], scores[1])

        layers = [dict(w=m.weight.tolist(), b=m.bias.tolist()) for m in (net[0], net[2], correct)]
        model = dict(layers=layers, filters=filters, harmonics=lab.HARMONICS,
                     basis=basis.tolist(), leakage=leakage.tolist())
        request = dict(model=model, x=x.tolist(), rows=base.tolist(),
                       cases=[lab.settings()[k] for k in ("d2", "s5")])
        script = """
            import { readFileSync } from 'node:fs';
            import { shapeSource } from './lab-source.mjs';
            const req = JSON.parse(readFileSync(0, 'utf8'));
            console.log(JSON.stringify(req.cases.map(config => {
              const rows = req.rows.map(x => Float32Array.from(x));
              shapeSource({}, rows, req.x.map(x => Float32Array.from(x)), req.model, config);
              return rows.map(row => [...row]);
            })));
        """
        raw = subprocess.check_output(["node", "--input-type=module", "-e", script],
                                      cwd=Path(__file__).parent, input=json.dumps(request).encode())
        expected = torch.stack((base + delta, lab.compensate(base, leakage, 3, .5)))
        torch.testing.assert_close(torch.tensor(json.loads(raw)), expected, atol=.0002, rtol=0)
