from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import phase, phase_fit


class Phase(unittest.TestCase):
    @patch.dict("os.environ", {"GITHUB_SHA": "revision", "GITHUB_RUN_ID": "421"})
    def test_save_preserves_an_existing_model(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "out").mkdir()
            model = work / "out/wide.json"
            model.write_text("model")
            with self.assertRaises(FileExistsError):
                phase.save(work, "wide", {})
            self.assertEqual(model.read_text(), "model")

    def test_shared_development(self):
        rows = phase.prompts(["d2", "h0"])
        self.assertEqual(len({r["text"] for r in rows}), 24)
        self.assertEqual([r["index"] for r in rows], list(range(24)))
        for r in rows:
            r["heard"] = {n: dict.fromkeys(("ctc", "whisper"), r["text"][:-1].lower()) for n in r["names"]}
            r["quality"] = {"h0": {"utmos": 3}, "d2": {"utmos": 2}}
        result = phase.metrics(rows)
        self.assertLess(result["ranks"]["h0"], result["ranks"]["d2"])
        for r in rows:
            r["heard"]["h0"]["ctc"] = "unknown"
        self.assertGreater(phase.metrics(rows)["ranks"]["h0"], phase.metrics(rows)["ranks"]["d2"])
        del rows[0]["quality"]["h0"]
        with self.assertRaises(ValueError):
            phase.means(rows)

    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_wide_context_matches_javascript_at_both_sides_of_a_gap(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(24)
        net = phase_fit.model()
        x = torch.randn(36, 376)
        base = torch.randn(36, 40).clamp(-2.5, 3)
        linked = torch.ones(35, dtype=torch.bool)
        linked[13] = False
        data = dict(model=phase_fit.serialize(net), x=x.tolist(), db=(base * 20 - 60).tolist())
        script = """
            import { readFileSync } from "node:fs";
            import { predictWide } from "./phase-wide.mjs";
            const { model, x, db } = JSON.parse(readFileSync(0, "utf8"));
            x.splice(14, 0, null);
            db.splice(14, 0, Array(40).fill(-120));
            const predicted = predictWide(model)(x, db.map(r => Float32Array.from(r)), .8);
            console.log(JSON.stringify(predicted.map(r => [...r])));
        """
        output = subprocess.check_output(["node", "--input-type=module", "-e", script],
                                          cwd=Path(__file__).parent, input=json.dumps(data), text=True)
        actual = json.loads(output)
        self.assertEqual(actual.pop(14), [-120]*40)
        target = (base + .8 * net(phase_fit.context(x, base, linked))).clamp(-2.5, 3)
        torch.testing.assert_close(torch.tensor(actual), 20*target-60, rtol=0, atol=.0001)
