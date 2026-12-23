from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import unittest

from training import transfer


@unittest.skipUnless(find_spec("torch"), "Requires the CPU training dependencies")
class TransferTest(unittest.TestCase):
    def test_waveform_and_gradient_match_the_speech_path(self):
        import torch
        t = torch.arange(1447) / 24000
        dry = 0.15 * (torch.sin(1320 * t) + torch.cos(65900 * t))
        dry[:350] = 0
        db = -44 + 11 * torch.cos(torch.arange(7 * 40).reshape(7, 40) * 0.31)
        db[2] = -120
        db[4] = -1
        script = """
            import {readFileSync} from 'node:fs';
            import {reconstruct} from './trajectory.mjs';
            const [x, db] = JSON.parse(readFileSync(0, 'utf8'));
            const y = reconstruct(new Float32Array(x), db.map(d => new Float32Array(d)));
            console.log(JSON.stringify(Array.from(y)));
        """
        raw = subprocess.check_output(
            ["node", "--input-type=module", "-e", script], text=True,
            cwd=Path(__file__).resolve().parents[1],
            input=json.dumps([dry.tolist(), db.tolist()]),
        )
        db.requires_grad_()
        y = transfer.render(dry, db)
        torch.testing.assert_close(y, torch.tensor(json.loads(raw)), atol=2e-6, rtol=0)
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(db.grad).all())
        self.assertTrue(db.grad.abs().sum() > 0)
        self.assertEqual(db.grad[2].abs().sum(), 0)

    def test_silent_tail_and_frame_count(self):
        import torch
        for length in (1, 239, 240, 241):
            apply = transfer.prepare(torch.zeros(length))
            rows = (length + 239) // 240
            silence = torch.full((rows, 40), -120.)
            self.assertTrue(torch.equal(apply(silence), torch.zeros(length)))
            self.assertTrue(apply(silence + 70).abs().sum() > 0)
            with self.assertRaises(ValueError):
                apply(silence[:-1])
