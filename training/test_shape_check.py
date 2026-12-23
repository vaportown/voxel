from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

from . import shape_check, shape_select


class Confirmation(unittest.TestCase):
    def test_frozen_labial_panels(self):
        audit = shape_check.labial_audit
        self.assertEqual(audit.verify(), audit.MODEL)
        with patch.object(Path, "read_bytes", side_effect=[b'{}', b'corrupt']):
            with self.assertRaisesRegex(ValueError, "labial model"):
                audit.verify()
        for lane, cases in [("labialtext", audit.sentences()), ("labialpairs", audit.pairs())]:
            settings = shape_check.options(lane)
            self.assertEqual(shape_check.confirm_cases(audit.NAMES[0], **settings), cases)
        self.assertIn("labialcheck", shape_check.REGRESSION)

    def test_all_flow_panels_use_the_same_choice_and_score_the_full_pairs(self):
        names = ["tr2", "sm2", "teacher"]
        with patch.object(shape_check.flow_select, "verify", return_value=tuple(names[:2])) as lock, \
                patch.object(shape_check.shape, "verify", return_value={}), \
                patch.object(Path, "read_bytes", return_value=b"test"):
            for lane in ("passage", "listening", "flowcheck"):
                self.assertEqual(shape_check.verify(Path("work"), **shape_check.options(lane)), tuple(names[:2]))
            self.assertEqual(lock.call_count, 3)
        rows = shape_check.confirm_cases(names[0], flow="listening")
        self.assertEqual(len(rows), 64)
        for row in rows:
            self.assertEqual(row.pop("names"), names)
            row["quality"] = {n: dict(utmos=3., equalEdges=3.) for n in names}
            row["heard"] = {n: dict(ctc=row["text"][:-1].lower(), whisper="") for n in names}
            row["losses"] = {n: [1., 2.] for n in names}
        report = shape_check.confirm_report(names[0], rows, flow="listening")
        self.assertNotIn("paired", report["scores"]["teacher"]["ctc"])
        self.assertEqual(report["audit"]["combined"]["values"]["sm2"]["matched"], 32)
        self.assertEqual(len(shape_check.confirm_cases(names[0], flow="passage")), 48)

    def test_exploratory_anchors_cannot_raise_fresh_place_scores(self):
        rows = shape_check.confirm_cases("pc2", flow="placepairs")
        for row in rows:
            names = row.pop("names")
            anchor = row["group"] == "anchor"
            text = row["text"][:-1].lower() if anchor else ""
            row["heard"] = {n: dict(ctc=text, whisper=text) for n in names}
            row["quality"] = {n: dict(utmos=4. if anchor else 2., equalEdges=3. if anchor else 1.) for n in names}
            row["losses"] = {n: [1., 2.] if anchor else [2., 1.] for n in names}
        with patch("builtins.print"):
            report = shape_check.confirm_report("pc2", rows, flow="placepairs")
        self.assertEqual((len(report["rows"]), len(report["anchorRows"])), (32, 4))
        self.assertEqual(report["scores"]["pc2"]["ctc"]["hits"], 0)
        self.assertEqual(report["quality"]["pc2"], 2.)
        self.assertEqual(report["equalEdges"]["pc2"], 1.)
        self.assertEqual(report["audit"]["combined"]["values"]["pc2"]["matched"], 0)
        self.assertEqual(report["audit"]["anchors"]["tip"]["values"]["pc2"]["matched"], 1)

    def test_both_word_lanes_verify_the_diction_lock(self):
        work = Path("experiment")
        for lane in ("words", "wordcheck"):
            with self.subTest(lane=lane), patch.object(shape_check.shape, "verify", return_value={}), \
                    patch.object(Path, "read_bytes", return_value=b"weights"), \
                    patch.object(shape_check.word_select, "verify", return_value=("wb1", "sm2")) as lock:
                self.assertEqual(shape_check.verify(work, **shape_check.options(lane)), ("wb1", "sm2"))
                lock.assert_called_once_with(work, {"dynamic": shape_check.sha256(b"weights").hexdigest()})
        with self.assertRaises(ValueError):
            shape_check.options("diction")

    def test_words_score_against_sm2_and_audit_all_targets(self):
        rows = shape_check.confirm_cases("wb1", words=True)
        self.assertEqual(len(rows), 48)
        for row in rows:
            names = row.pop("names")
            self.assertEqual(names, ["wb1", "sm2", "rp2", "teacher"])
            text = row["text"][:-1].lower()
            row["heard"] = {n: dict(ctc=text, whisper=text) for n in names}
            row["quality"] = {n: dict(utmos=3., equalEdges=3.25) for n in names}
        rows[0]["heard"]["sm2"]["ctc"] = ""
        with patch("builtins.print"), patch.object(shape_check.word_audit.clarity.phase, "DRAWS", 50):
            result = shape_check.confirm_report("wb1", rows, **shape_check.options("words"))
        combined = result["audit"]["combined"]
        self.assertEqual(combined["targets"], 48)
        self.assertEqual(combined["values"]["sm2"]["targetMisses"], dict(ctc=1, whisper=0))
        self.assertNotIn("paired", result["scores"]["sm2"]["ctc"])
        self.assertEqual(result["scores"]["wb1"]["ctc"]["paired"]["word_edits_delta"],
                         -len(rows[0]["text"].split()))
        self.assertEqual(result["equalEdges"]["wb1"], 3.25)

    def test_reject_partial_comparison(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            shape_select.lock(None, "1", ["duel"])

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_edges(self):
        import numpy as np
        with self.assertRaises(ValueError):
            shape_check.equal_edges(np.zeros(24000))
        tone = np.ones(2400, dtype=np.float32)
        take = np.concatenate([tone, np.zeros_like(tone), tone])
        a = shape_check.equal_edges(np.pad(take, (4800, 1440)))
        b = shape_check.equal_edges(np.pad(take * .25, (720, 7200)))
        np.testing.assert_allclose(a, b)
        self.assertFalse(a[:3600].any() or a[-3600:].any())
        self.assertTrue(a.max() > 0)
        self.assertFalse(a[len(a)//2])
