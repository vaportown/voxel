from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from . import shape_check, stop_wave_audit as audit


def recorded(rows):
    for row in rows:
        names = row.pop("names")
        row["heard"] = {n: dict(ctc=row["text"][:-1].lower(), whisper="") for n in names}
        if row["set"] == "listening":
            row["losses"] = {n: [1., 2.] for n in names}
        row["quality"] = {n: dict(utmos=3., equalEdges=3.) for n in names}
    return rows


class WaveformComparison(unittest.TestCase):
    def test_primary_and_input_pins(self):
        self.assertEqual(audit.verify(), audit.MODEL)
        with patch.object(Path, "read_bytes", side_effect=[b'{}', b'invalid']):
            with self.assertRaisesRegex(ValueError, "waveform model"):
                audit.verify()
        self.assertIn("wavecheck", shape_check.REGRESSION)
        for lane, cases in (("wavetext", audit.sentences()), ("wavepairs", audit.pairs())):
            opts = shape_check.options(lane)
            self.assertEqual(shape_check.confirm_cases("sw1", **opts), cases)
            self.assertTrue(all(c["names"] == ["sw1", "sw0", "sw2", "sm2", "teacher"] for c in cases))

    def test_exact_targets_and_controls(self):
        rows = recorded(audit.sentences())
        self.assertEqual(len(rows), 48)
        rows[0]["heard"]["sw1"]["ctc"] = "pollens"
        rows[17]["heard"]["sw1"]["ctc"] = ""
        rows[32]["heard"]["sw1"]["ctc"] = ""
        with patch("builtins.print"):
            report = shape_check.confirm_report("sw1", rows, flow="wavetext")
        block = report["audit"]["combined"]
        self.assertEqual((block["words"], block["targets"]), (283, 48))
        score = block["values"]["sw1"]
        self.assertEqual(score["targetMisses"], dict(ctc=3, whisper=48))
        self.assertEqual([score["stopHits"][s]["ctc"] for s in "pbtk"], [7, 7, 8, 8])
        self.assertEqual(report["audit"]["onset"]["values"]["sw1"]["stopHits"]["b"]["ctc"], 4)
        with self.assertRaises(ValueError):
            audit.summarize(dict(winner="sw0", rows=rows))

    def test_word_directions_preserve_the_pair(self):
        rows = recorded(audit.pairs())
        self.assertEqual(len(rows), 32)
        self.assertTrue(all("clock" not in r for r in rows))
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertNotEqual(a["stop"], b["stop"])
            self.assertEqual(a["text"], b["foil"])
            a["losses"]["sw1"] = [1., 3.]
        rows[0]["losses"]["sw1"] = [2., 1.]
        rows[0]["heard"]["sw1"]["ctc"] = rows[1]["text"][:-1].lower()
        with patch("builtins.print"):
            report = shape_check.confirm_report("sw1", rows, flow="wavepairs")
        self.assertNotIn("paired", report["scores"]["sm2"]["ctc"])
        block = report["audit"]["combined"]
        score = block["values"]["sw1"]
        self.assertEqual((score["matched"], score["ties"], score["choices"]), (15, 1, 31))
        self.assertEqual(score["byStop"]["p"], dict(trials=8, hits=dict(ctc=7, whisper=0), choices=7, ties=0))
        self.assertEqual(block["paired"]["sm2"]["margin"], dict(median=0, improved=15, regressed=1))

    def test_incomplete_mislabeled_or_retimed_pairs_rejected(self):
        rows = recorded(audit.pairs())
        for change in (lambda rs: rs.pop(), lambda rs: rs[0].update(stop="t"),
                       lambda rs: rs[2].update(clock="retimed"), lambda rs: rs[1].update(foil="different"),
                       lambda rs: rs[5]["losses"].update(sw1=[1, float("inf")])):
            copy = deepcopy(rows)
            change(copy)
            with self.assertRaises(ValueError):
                audit.contrasts(copy)
