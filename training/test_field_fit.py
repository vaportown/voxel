from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import field_fit as f


class FieldFit(unittest.TestCase):
    @patch.dict(os.environ,GITHUB_RUN_ID="11",GITHUB_SHA="def")
    def test_collection_pins_order_and_bounds(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for i, mode in enumerate(f.MODES):
                path = root/f"slice-phase-fieldfit-{i}"/"fit.json"
                path.parent.mkdir()
                fit = dict(header=f.header(mode),gains=[[1.]*7 for _ in range(len(f.CAPS)*3)],
                           gradient=[.2]*f.EPOCHS)
                path.write_bytes(f.feedback.encode(fit))
            f.collect(root)
            out = root/"slice-phase-fieldfit-0"/"out"
            self.assertEqual(f.sha256((out/"field-model.json").read_bytes()).hexdigest(),
                             json.loads((out/"field-report.json").read_bytes())["sha256"])
            with patch.dict(os.environ,GITHUB_RUN_ID="12"),self.assertRaises(ValueError):
                f.collect(root)
            fit["gains"][2][5]=5.
            path.write_bytes(f.feedback.encode(fit))
            with self.assertRaises(ValueError):
                f.collect(root)

    @unittest.skipUnless(find_spec("numpy"),"CPU fitting worker")
    def test_teacher_clock_after_a_shift_and_two_different_speeds(self):
        import numpy as np
        # Shift by 10 ms. Leave out the first and last windows in silence.
        start = 199.5/16000-.010
        knots = np.array([[start+.015,.005], [start+.060,.095], [start+.105,.1175]])
        i, offsets = f.correspondence(knots,7,8,240)
        np.testing.assert_array_equal(i,[1,2,3,4,5])
        teacher = np.array([.015,.055,.095,.105,.115])
        np.testing.assert_allclose(offsets,(teacher*16000-199.5)/320,atol=1e-8)

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"),"CPU fitting worker")
    def test_warp_and_both_losses_reach_the_gains(self):
        import numpy as np
        import torch
        torch.set_num_threads(1)
        knots=np.array([[0.,0.],[.2,.2]])
        idx, pos = f.correspondence(knots,6,6,0)
        np.testing.assert_array_equal(idx,np.arange(6))
        np.testing.assert_allclose(pos,np.arange(6),atol=1e-8)
        row=dict(pcm=torch.ones(12)*.05,bands=torch.eye(12,7),left=torch.ones(12,dtype=torch.long),
                 right=torch.full((12,),2,dtype=torch.long),w=torch.full((12,1),.5))
        gains=torch.zeros((2,7),requires_grad=True,dtype=torch.double)
        x=f.waveform(row,gains)
        a=x.view(1,6,2)
        target=torch.tensor([1.,2.]).expand_as(a)
        distance=f.acoustic_loss(a,target,knots,0)
        for mode in f.MODES:
            loss=f.objective(x.mean(),distance,mode)
            gradient,=torch.autograd.grad(loss,gains,retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue((gradient.abs().sum(1)>0).all())
