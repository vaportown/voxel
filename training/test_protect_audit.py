from pathlib import Path
from unittest.mock import patch
import unittest

from . import protect_audit as audit, protect, phase_audit as phase


def fixture(lane):
    rows = protect.sentences(lane)
    for row in rows:
        names = row.pop("names")
        text = row["text"][:-1].lower()
        row["heard"] = {n: dict(ctc=text, whisper=text) for n in names}
        if row["set"] == "ordinary" and lane == "fieldretain":
            row["heard"]["vc1"]["whisper"] = ""
        row["quality"] = {n: dict(utmos=3., equalEdges=3.) for n in names}
        row["audio"] = {}
        for n in (*protect.MODES, "vc1"):
            cue = {k: dict(count=2, sumDb=8. if n == "vc1" else 4.) for k in ("burst", "fricative")}
            extra = 0. if n == "vc1" else 1.
            row["audio"][n] = dict(cue=cue, seconds=2., ms=110.+extra, correctionMs=extra, vocoderMs=10.)
    return dict(run="1", commit="abc", parents={"model": "a"}, winner="pr1",
                selectionRun="fixed-protect", rows=rows)


@patch.object(phase, "DRAWS", 80)
class ProtectAudit(unittest.TestCase):
    def test_stratified_ratios(self):
        # Every draw has the same group mix. A single group with more
        # events gets more weight in the error per event.
        data = {"vc1": [4.]*48, "pr1": [1.]*24 + [3.]*24}
        result = audit.paired(data, [3]*24+[1]*24)
        self.assertEqual(result["pr1"]["ci95"], [-1.,-1.])
        self.assertEqual(result["pr1"]["delta"], -1.)
        with self.assertRaises(ValueError):
            audit.paired(data, [1]*47)
        with self.assertRaises(ValueError):
            audit.paired(data, [0]*48)

    def test_confirm_shared_decode_and_dictionary(self):
        first, second = [fixture(k) for k in protect.PANELS]
        words = {w: ("K",) for s in (first,second) for r in s["rows"] for w in r["text"][:-1].lower().split()}
        with patch.object(audit.consonant_audit, "load", return_value=words):
            stats = audit.confirmation(first, second, Path("dictionary"))["combined"]
            self.assertEqual((stats["sentences"], stats["words"]), (96, 559))
            self.assertEqual(stats["lexical"]["whisper"]["vc1"]["consonants"]["edits"], 140)
            self.assertEqual(stats["lexical"]["whisper"]["pr1"]["words"]["edits"], 0)
            self.assertEqual(stats["cue"]["pr1"]["burst"]["db"], 2)
            self.assertEqual(stats["cue"]["pr1"]["burst"]["delta"], -2)
            self.assertEqual(stats["timing"]["pr1"]["correctionMs"], .5)
            for bad in (first, dict(second, run="2"), dict(second,winner="pr2")):
                with self.assertRaises(ValueError):
                    audit.confirmation(first, bad, "dictionary")
            row = first["rows"][0]["audio"]["pr1"]
            row["seconds"] = 1.
            with self.assertRaisesRegex(ValueError, "shared decode"):
                audit.confirmation(first,second,"dictionary")
            row["cue"]["burst"]["count"] = 3
            with self.assertRaisesRegex(ValueError, "count mismatch"):
                audit.acoustic(first["rows"])
