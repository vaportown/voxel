from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import student


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class StudentTests(unittest.TestCase):
    def test_filter_and_sample_positions(self):
        import torch
        import numpy as np
        rng = np.random.default_rng(145)
        kernel = np.sinc(np.arange(-48, 49)*2/3) * np.hanning(97)
        kernel /= kernel.sum()
        for n in [193, 194, 195]:
            pcm = rng.normal(size=n).astype(np.float32)
            y = np.convolve(pcm, kernel, mode="same")
            expected = np.interp(np.arange(0, n, 1.5), np.arange(n), y)
            x = torch.tensor(pcm, requires_grad=True)
            result = student.resample(x)
            np.testing.assert_allclose(result.detach(), expected, atol=3e-6)
            result.square().mean().backward()
            self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)

    def test_quantized_round_trip(self):
        import torch
        sizes = [4, 6, 8, 40]
        data = dict(version=2, inputs=4,
                    layers=[dict(b=[0.]*n, s=.001, w=[127]*(n*m))
                            for m,n in zip(sizes, sizes[1:])])
        net = student.network(data)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"fit.json"
            student.snapshot(net, path)
            recovered = student.network(dict(inputs=4, **json.loads(path.read_text())))
            x = torch.randn(7, 4)
            torch.testing.assert_close(recovered(x), net(x))
