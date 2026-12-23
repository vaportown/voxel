from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import nuclei, phase_audit, vocoder


class Nuclei(unittest.TestCase):
    def test_distinct_fixed_panels_and_consistent_origins(self):
        first, second = [nuclei.sentences(k) for k in nuclei.PANELS]
        self.assertEqual(len({r["text"] for r in first + second}), 96)
        self.assertTrue(all(r["names"] == list(nuclei.NAMES) for r in first + second))
        report = dict(run="1", commit="x", parents=["a"], winner="nj1", selectionRun="fixed-nuclei", rows=first)
        with self.assertRaisesRegex(ValueError, "Mixed"):
            nuclei.confirmation(report, dict(report, commit="y"), None)
        with self.assertRaisesRegex(ValueError, "distinct"):
            nuclei.confirmation(report, report, None)
        with self.assertRaisesRegex(ValueError, "source"):
            nuclei.confirmation(report, dict(report, winner="njv"), None)

    @patch.object(phase_audit, "DRAWS", 80)
    @patch.object(nuclei.join_audit, "measure", return_value={})
    def test_estimates_separate_dry_and_reconstructed_changes(self, _):
        reports = []
        for lane in nuclei.PANELS:
            rows = nuclei.sentences(lane)
            for row in rows:
                row["heard"], row["audio"], row["quality"] = {}, {}, {}
                for n in row.pop("names"):
                    ref = row["text"][:-1].lower()
                    row["heard"][n] = dict(whisper="" if n == "pr1" else ref, ctc=ref)
                    value = dict(nj0=2., fd1=2.5, njv=3.5, nj1=3.25).get(n, 3.)
                    row["quality"][n] = dict(utmos=value, equalEdges=value)
                    if n in nuclei.SOURCES:
                        row["audio"][n] = dict(seconds=2., ms=120., vocoderMs=50., correctionMs=1.)
            reports.append(dict(run="1", commit="x", parents=["a"], winner="nj1",
                                selectionRun="fixed-nuclei", rows=rows))
        result = nuclei.confirmation(*reports, None)["combined"]
        self.assertEqual(result["paired"]["pr1"]["utmos"]["delta"], .25)
        self.assertEqual(result["paired"]["pr1"]["whisper"]["delta"], -1.)
        self.assertEqual(result["diagnostics"]["nj0"]["paired"]["utmos"]["ci95"], [-.5, -.5])
        self.assertEqual(result["diagnostics"]["njv"]["paired"]["equalEdges"]["delta"], .5)
        self.assertEqual(result["diagnostics"]["njw"]["paired"]["whisper"]["delta"], -1.)
        self.assertEqual(result["timing"]["pr1"]["ms"], 60.)
        reports[0]["rows"].pop()
        with self.assertRaisesRegex(ValueError, "48 sentences"):
            nuclei.confirmation(*reports, None)

    @unittest.skipUnless(find_spec("numpy"), "CPU evaluation")
    def test_one_frozen_decoder_and_protection_per_source(self):
        import numpy as np
        for repeat, names in [(False, nuclei.NAMES), (True, nuclei.REPEAT), (True, (*nuclei.REPEAT, "base"))]:
            with self.subTest(names=names), TemporaryDirectory() as tmp, patch.object(vocoder, "predictor") as net:
                root = Path(tmp)
                def path(i, name):
                    return root / name
                raw = {}
                originals = {}
                events = [[.01,.03,"fricative"]]
                for n in names:
                    key = nuclei.SOURCES.get(n, n)
                    if key not in raw and n != "teacher":
                        raw[key] = dict(ms=1)
                        x = np.sin(np.arange(1200)*len(raw)).astype("<f4")*.1
                        x.tofile(path(0, key))
                        originals[key] = x
                rows = [dict(names=list(names))]
                info = {"0": dict(metrics=raw, samples=1200, obstruents=events)}
                net.return_value.side_effect = lambda x: .5*x
                nuclei.render(root, [0], rows, info, path, regression=repeat)
                net.assert_called_once_with(root)
                self.assertEqual(list(info["0"]["metrics"]), [n for n in names if n != "teacher"])
                self.assertEqual(net.return_value.call_count, 2 if repeat else 4)
                for n in names:
                    if n == "teacher":
                        continue
                    x = originals[nuclei.SOURCES.get(n, n)]
                    expected = nuclei.protect.restore(x, .5*x, events, "pr1") if n in nuclei.SOURCES else x
                    np.testing.assert_array_equal(np.fromfile(path(0,n), dtype="<f4"), expected)
                info["0"].update(samples=1199, metrics={k:dict(ms=1) for k in originals})
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    nuclei.render(root, [0], rows, info, path, regression=repeat)
