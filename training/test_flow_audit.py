import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import flow_audit as audit


def fixture():
    rows = []
    names = ("fs0", *audit.CONTROLS)
    for index, (group, text) in enumerate(audit.manifest()):
        heard = {n: dict(ctc=text[:-1], whisper=text[:-1].upper()) for n in names}
        quality = {n: dict(utmos=4.) for n in names}
        rows.append(dict(index=index, set=group, text=text, heard=heard, quality=quality))
    return dict(winner=names[0], rows=rows)


class FlowAudit(unittest.TestCase):
    def test_targets_and_sentences_are_separate_measures(self):
        report = fixture()
        rows = report["rows"]
        # One non-target substitution, one inflected target, one omission.
        rows[0]["heard"]["fs0"]["ctc"] = "olive oil goes into this soup"
        rows[16]["heard"]["fs0"]["whisper"] = "bacons makes this soup taste better"
        rows[-1]["heard"]["sm2"]["ctc"] = ""
        stats = audit.summarize(report)
        self.assertEqual(set(stats["combined"]["paired"]), {"sm2", "teacher"})
        for group, expected in zip(audit.SETS, (97, 96, 96), strict=True):
            self.assertEqual(stats[group]["targets"], 16)
            self.assertEqual(stats[group]["words"], expected)
        values = stats["combined"]["values"]
        self.assertEqual(values["fs0"]["edits"], dict(ctc=1, whisper=1))
        self.assertEqual(values["fs0"]["targetMisses"], dict(ctc=0, whisper=1))
        self.assertEqual(values["sm2"]["targetMisses"], dict(ctc=1, whisper=0))
        self.assertEqual(stats["voiced"]["values"]["fs0"]["targetMisses"]["whisper"], 1)
        self.assertEqual(stats["aspirated"]["values"]["sm2"]["targetMisses"]["ctc"], 1)
        self.assertEqual(stats["combined"]["paired"]["teacher"]["ctc"]["delta"], 1 / 289)

    def test_require_controls_and_fixed_order(self):
        for change in (lambda report: report.update(winner="sm2"),
                       lambda report: report["rows"].reverse(),
                       lambda report: report["rows"][12]["quality"].pop("teacher"),
                       lambda report: report["rows"][16].update(set="aspirated"),
                       lambda report: report["rows"][32]["heard"].pop("sm2")):
            report = fixture()
            change(report)
            with self.assertRaises(ValueError):
                audit.summarize(report)

    def test_reject_incomplete_or_leaky_prompts(self):
        for change in (lambda rows: rows.pop(),
                       lambda rows: rows[0].update(target="other"),
                       lambda rows: rows[0].update(target=rows[1]["target"]),
                       lambda rows: rows[1].update(text="Highway goes into this light.")):
            panel = json.loads(Path(__file__).with_name("flow-lines.json").read_bytes())
            change(panel["ordinary"])
            with patch.object(Path, "read_bytes", return_value=json.dumps(panel).encode()):
                with self.assertRaises(ValueError):
                    audit.manifest()

    def test_consensus_uses_teacher_only_for_eligibility(self):
        report = fixture()
        rows = report["rows"]
        rows[0]["heard"]["teacher"]["ctc"] = ""
        rows[0]["heard"]["sm2"] = dict(ctc="", whisper="")
        rows[1]["heard"]["sm2"] = dict(ctc="", whisper="")
        rows[2]["heard"]["fs0"]["ctc"] = ""
        stats = audit.consensus(report, "flow")["ordinary"]
        self.assertEqual((stats["total"], stats["eligible"]), (16, 15))
        self.assertEqual(stats["voices"]["sm2"], dict(both=14, one=0, missed=[audit._panel("flow")[1][1]]))
        self.assertEqual(stats["voices"]["fs0"], dict(both=14, one=1, missed=[]))
        with self.assertRaises(ValueError):
            audit.consensus(report, "cycle")

    def test_shared_sentences_keep_the_same_reference_for_each_trial(self):
        rows = []
        for i, (group, text) in enumerate(audit.manifest("dispersion")):
            rows.append(dict(set=group, text=text, index=i,
                             heard={n: dict(ctc=text[:-1], whisper=text[:-1]) for n in audit.SHARED},
                             quality={n: dict(utmos=3.) for n in audit.SHARED}))
        report = dict(winner="cy0", rows=rows)
        rows[0]["heard"]["sm2"]["ctc"] += " extra"
        rows[2]["heard"]["fx0"]["ctc"] += " typo"
        stats = audit.shared_summary(report)["combined"]
        self.assertEqual(stats["words"], 291)
        self.assertEqual(stats["paired"]["sm2"]["ctc"]["delta"], -1/291)
        self.assertEqual(stats["secondary"]["ft2"]["ctc"]["delta"], -1/291)
        self.assertEqual(stats["secondary"]["fx0"]["ctc"]["delta"], 0)
        with self.assertRaises(ValueError):
            audit.shared_summary(dict(report, winner="ft2"))
        rows[1]["heard"].pop("fx0")
        with self.assertRaises(ValueError):
            audit.shared_summary(report)
