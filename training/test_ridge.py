from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import ridge


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Requires CPU PyTorch and NumPy")
class RidgeFit(unittest.TestCase):
    def test_duplicate_inputs_and_probe_isolation(self):
        import numpy as np
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            shape = dict(inputs=1, outputs=40, drillProbes=1,
                         train=dict(rows=2, frames=2), probe=dict(rows=33, frames=35))
            initial = dict(version=4, layers=[
                dict(s=0.1, w=[1], b=[0]),
                dict(s=0.1, w=[1, 1], b=[1, 1]),
                dict(s=0.001, w=[127, -127] * 40, b=[0] * 40),
            ])
            (work / "dimensions.json").write_text(json.dumps(shape))
            (work / "initial.json").write_text(json.dumps(initial))
            # Identical hidden rows give a rank-one design. The starting
            # weights cancel, so the prediction in every band is -60 dB.
            train = np.zeros((2, 44), dtype="<f4")
            train[:, 1:41] = -40
            train[:, -2] = [0, 1]
            train.tofile(work / "train.f32")
            probe = np.zeros((35, 44), dtype="<f4")
            probe[:, 1:41] = -80
            probe[:3, 1:41] = -40
            probe[:, -2] = [2, 2, 2, *range(3, 35)]
            probe.tofile(work / "probe.f32")

            result = ridge.fit(work)
            payload = (work / "adapted.json").read_bytes()
            profile = json.loads(payload)
            self.assertEqual(json.loads((work / "ridge.json").read_text()), result)
            self.assertEqual(profile["version"], 4)
            self.assertEqual(profile["layers"][:-1], initial["layers"][:-1])
            self.assertEqual(result["bytes"], len(payload))
            self.assertEqual(result["updatedParameters"], 120)
            self.assertEqual(result["penalty"], 0.1)
            self.assertEqual(result["train"]["before"], 20)
            self.assertEqual(result["drills"], result["train"])
            self.assertLess(result["train"]["after"], 1)
            self.assertGreater(result["ordinary"]["after"], 39)
            # SiLU(1) appears twice alongside the regularized intercept.
            expected = 1 / (1.05 + 2 * (1 / (1 + math.exp(-1))) ** 2)
            self.assertAlmostEqual(profile["layers"][-1]["b"][0], expected, places=6)

            probe[:, 1:41] = -60
            probe.tofile(work / "probe.f32")
            second = ridge.fit(work)
            self.assertEqual((work / "adapted.json").read_bytes(), payload)
            self.assertEqual(result["train"], second["train"])
            self.assertEqual(second["probe"]["before"], 0)
