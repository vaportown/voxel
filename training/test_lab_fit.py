from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import unittest

from . import lab_fit as lab


class LabFit(unittest.TestCase):
    def test_distinct_grid(self):
        configs = lab.variants()
        self.assertEqual(len(configs), 96)
        self.assertEqual(len({tuple(c.values()) for c in configs.values()}), 96)
        for family in ("residual", "context", "weights"):
            self.assertEqual(sum(c["family"] == family for c in configs.values()), 32)

    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_js_matches_torch_with_gaps_and_bidirectional_context(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(57)
        net = torch.nn.Sequential(torch.nn.Linear(184, 48), torch.nn.SiLU(),
                                  torch.nn.Linear(48, 80))
        x = torch.randn(7, 376)
        base = torch.randn(7, 40).clamp(-2.5, 3)
        linked = torch.tensor([True, True, False, True, True, True])
        cases = [lab.variants()[key] for key in ("r00", "c11", "w31")]
        data = dict(model=lab.serialize(net), cases=cases, x=x.tolist(),
                    db=(base * 20 - 60).tolist())
        script = """
            import { readFileSync } from "node:fs";
            import { correct } from "./lab-predict.mjs";
            const { model, cases, x, db } = JSON.parse(readFileSync(0, "utf8"));
            const features = x.map(row => Float32Array.from(row));
            features.splice(3, 0, null);
            console.log(JSON.stringify(cases.map(config => {
              const rows = db.map(row => Float32Array.from(row));
              rows.splice(3, 0, new Float32Array(40).fill(-120));
              correct(rows, features, model, config);
              rows.splice(3, 1);
              return rows.map(row => [...row]);
            })));
        """
        output = subprocess.check_output(["node", "--input-type=module", "-e", script],
                                         cwd=Path(__file__).parent, input=json.dumps(data), text=True)
        for config, actual in zip(cases, json.loads(output), strict=True):
            inputs = lab.context(base, x, linked, config["lag"], config["bias"])
            expected = lab.corrected(base, net(inputs), config)
            torch.testing.assert_close(torch.tensor(actual), expected, rtol=0, atol=0.0001)
