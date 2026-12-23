from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import resynthesis, sweep, vocoder, phase_audit


class Resynthesis(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "CPU speech worker")
    def test_render_reuses_both_voices_and_preserves_order_for_the_collector(self):
        import numpy as np
        rows = resynthesis.sentences()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def path(i,n):
                return root/f"fresh-{i}-{n}.f32"

            info = {"2":dict(metrics={n:dict(ms=20.,rms=.1,peak=.2,rail=0) for n in ("fd1","sm2")})}
            for n,v in (("fd1",.12),("sm2",.23)):
                np.full(1248,v,dtype=np.float32).tofile(path(2,n))
            with patch.object(vocoder,"predictor",return_value=lambda x:-x):
                resynthesis.render(root,[2],rows,info,path)
            for variant,n in resynthesis.SOURCES.items():
                actual = np.fromfile(path(2,variant),dtype="<f4")
                np.testing.assert_array_equal(actual,-np.fromfile(path(2,n),dtype="<f4"))
            self.assertEqual(list(info["2"]["metrics"]), list(resynthesis.NAMES[:-1]))
            with patch.object(vocoder,"predictor",return_value=lambda x:x),self.assertRaises(ValueError):
                resynthesis.render(root,[2],rows,info,path)

    @patch.object(phase_audit,"DRAWS",80)
    def test_time_excludes_loading_and_counts_the_source_once(self):
        cases = resynthesis.sentences()
        rows = []
        for row in cases:
            r = row.copy()
            names = r.pop("names")
            r["heard"] = {n:dict(ctc="",whisper="") for n in names}
            r["audio"] = {n:dict(ms=10.,rms=.1,peak=.2,rail=0) for n in names[:-1]}
            for name in ("vc1","vc0"):
                r["audio"][name].update(ms=25.,vocoderMs=15.,seconds=1.5)
            r["quality"] = {n:dict(utmos=3.,equalEdges=3.) for n in names}
            sweep.check_row(row,r,"fresh")
            rows.append(r)
        report = dict(rows=rows,winner="vc1")
        audit = resynthesis.summarize(report)
        self.assertEqual(audit["cost"]["vc1"]["extraMsPerSecond"],10.)
        self.assertAlmostEqual(audit["cost"]["vc0"]["totalMsPerSecond"],25/1.5)
        rows[0]["audio"]["vc0"]["ms"] = 40.
        with self.assertRaises(ValueError):
            resynthesis.summarize(report)
