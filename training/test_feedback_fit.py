from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from . import feedback_fit as f


class FeedbackFit(unittest.TestCase):
    def test_no_development_labels_in_training(self):
        rows = f.examples()
        self.assertEqual(len(rows),48)
        self.assertEqual(len({r["word"] for r in rows[:36]}),12)
        self.assertEqual(len({r["word"] for r in rows[36:]}),4)
        first, second = [{s for r in block for s in r["labels"]} for block in [rows[:36],rows[36:]]]
        self.assertFalse(first & second)
        self.assertEqual([r["split"] for r in rows],["train"]*36+["development"]*12)

    @patch.dict(os.environ, GITHUB_RUN_ID="1", GITHUB_SHA="abc")
    def test_reject_wrong_mode_run_and_gain(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            fits = [dict(header=f.header(mode),gains=[[1.]*7 for _ in f.LIMITS],
                         gradient=[.1]*f.EPOCHS) for mode in f.FIT]
            f.publish(work, fits)
            self.assertEqual(json.loads((work/"out/feedback-model.json").read_bytes())["version"],1)
            for wrong in (fits[::-1], fits[:1]):
                with self.assertRaises(ValueError):
                    f.publish(work,wrong)
            with patch.dict(os.environ,GITHUB_RUN_ID="2"), self.assertRaises(ValueError):
                f.publish(work,fits)
            fits[1]["gains"][0][2] = 4.
            with self.assertRaises(ValueError):
                f.publish(work,fits)

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "CPU feedback worker")
    def test_recognition_preprocessing_and_gradient(self):
        import numpy as np
        import torch
        torch.set_num_threads(1)
        kernel = np.sinc(np.arange(-48,49)*2/3)*np.hanning(97)
        kernel /= kernel.sum()
        for size in (722,723,724):
            arr = np.random.default_rng(25).normal(size=size)
            y = np.interp(np.arange(0,len(arr),1.5), np.arange(len(arr)), np.convolve(arr,kernel,mode="same"))
            expected = ((y-y.mean())/np.sqrt(y.var()+1e-7)).astype("float32")
            actual = f.resample(torch.from_numpy(arr),torch.from_numpy(kernel).view(1,1,-1))
            np.testing.assert_allclose(actual.numpy(),expected,atol=1e-6)
        losses = torch.tensor([4.,5.,2.,6.],requires_grad=True)
        f.objective(losses,"contrast").backward()
        self.assertGreater(losses.grad[0].item(),0)
        self.assertTrue((losses.grad[1:] < 0).all())
        self.assertEqual(losses.grad.argmin().item(),2)
        self.assertEqual(f.objective(losses,"target"),losses[0])
        x = torch.zeros((5,7),dtype=torch.double,requires_grad=True)
        row = dict(start=2,end=37,audio=torch.zeros(40,dtype=torch.double),basis=torch.eye(35,dtype=torch.double))
        f.waveform(row,x).sum().backward()
        torch.testing.assert_close(x.grad,torch.full_like(x,f.math.log(10)/20),atol=1e-7,rtol=1e-6)
