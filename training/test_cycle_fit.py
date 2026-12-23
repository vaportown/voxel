from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import cycle_fit as fit
else:
    import cycle_fit as fit


class Sentences(unittest.TestCase):
    def test_rejects_probe_text_and_reordered_training_sentences(self):
        rows = [dict(text=str(i), split="train") for i in range(64)]
        digest = sha256("\n".join(r["text"] for r in rows).encode()).hexdigest()
        with patch.object(fit, "TRAIN", digest):
            fit.check_manifest(rows)
            for bad in (rows[:-1], rows[::-1], rows[:63] + [dict(rows[-1], split="test")],
                        rows[:63] + [dict(rows[-1], text="different")]):
                with self.assertRaises(ValueError):
                    fit.check_manifest(bad)


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class Periodicity(unittest.TestCase):
    def test_full_and_half_offsets_in_each_band(self):
        import numpy as np
        t = np.arange(4800) / fit.RATE
        for frequencies, expected in [([600, 1900, 4400, 8100], [1, 0, 1, 0]),
                                      ([700, 1800, 4500, 8200], [0, 1, 0, 1])]:
            signal = sum(np.sin(2*np.pi*f*t) for f in frequencies)
            power = fit.periodicity(signal, [.06, .09], [200, 0])
            np.testing.assert_allclose(power[0], expected, atol=.002)
            np.testing.assert_array_equal(power[1], np.zeros(4))

    def test_fractional_period_silence_and_invalid_alignment(self):
        import numpy as np
        t = np.arange(4800) / fit.RATE
        pitch = 211.31
        pcm = sum(np.sin(2*np.pi*pitch*i*t) for i in (3, 10, 20, 38))
        np.testing.assert_allclose(fit.periodicity(pcm, [.07], [pitch]), 1, atol=.002)
        with np.errstate(all="raise"):
            np.testing.assert_array_equal(fit.periodicity(t*0, [0, .1, .2], [80, 0, 600]), 0)
        for times, hz in (([.21], [210]), ([.1], [float("nan")]), ([.1, .2], [220])):
            with self.assertRaises(ValueError):
                fit.periodicity(pcm, times, hz)

    def test_exported_linear_layers_and_train_mean_baseline(self):
        import numpy as np
        x = np.array([[2, 1, 0], [1, 2, 3]], float)
        w1, b1 = np.array([[1, 0, -2], [-1, 0, .2]]), np.array([.4, .1])
        w2, b2 = np.arange(8).reshape(4, 2)/8, np.arange(4)/4
        center, scale = np.array([1, 1, 2]), np.array([.5, 2, .7])
        net = fit.fold(w1, b1, w2, b2, center, scale)
        hidden = np.tanh((x-center)/scale @ w1.T + b1)
        expected = 1/(1 + np.exp(-(hidden @ w2.T + b2)))
        np.testing.assert_allclose(fit.predict(x, json.loads(json.dumps(net))), expected)
        bands = fit.metrics(np.ones((3, 4)), np.zeros((2, 4)), np.full((2, 4), .25))["bands"]
        self.assertEqual([(b["rmse"], b["meanRmse"]) for b in bands], [(.25, 1.)] * 4)

    def test_held_out_frames_do_not_enter_optimizer(self):
        import numpy as np
        def sample(work, i):
            return np.full((2, 3), i), np.full((2, 4), i / 64)
        def trainer(x, y):
            self.assertEqual(x.shape, (112, 3))
            self.assertEqual(x.max(), 55)
            self.assertLess(y.max(), 56/64)
            return dict(w1=[[0]*3], b1=[0], w2=[[0]]*4, b2=[0]*4)
        with TemporaryDirectory() as tmp, patch.object(fit, "check_manifest"), \
                patch.object(fit, "examples", sample), patch.object(fit, "train", trainer), patch("builtins.print"):
            work = Path(tmp)
            (work / "manifest.json").write_text(json.dumps([{}]*64))
            fit.main(work)
            report = json.loads((work / "out/cycle-fit.json").read_bytes())
            self.assertEqual(report["validationFrames"], 16)
            self.assertEqual(report["trainMean"], [27.5 / 64] * 4)

    @unittest.skipUnless(find_spec("parselmouth"), "Requires Praat")
    def test_praat_track(self):
        import numpy as np
        t = np.arange(4800)/fit.RATE
        hz = fit.pitch_at(np.sin(2*np.pi*180*t), np.array([0., .09, .12, .2]))
        np.testing.assert_allclose(hz, [0, 180, 180, 0], atol=1.)
