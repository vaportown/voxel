import json
import unittest
from unittest.mock import patch

from . import clarity_audit as audit


def fixture():
    rows = []
    for index, (group, text) in enumerate(audit.manifest()):
        names = ("cx2", *audit.CONTROLS)
        heard = {n: dict(ctc=text[:-1], whisper="  " + text[:-1].upper()) for n in names}
        quality = {n: dict(utmos=4) for n in names}
        if group == "stops":
            heard["cx2"]["ctc"] = ""
            quality["cx2"]["utmos"] = 1
        rows.append(dict(index=index, set=group, text=text, heard=heard, quality=quality))
    return dict(winner="cx2", rows=rows)


class ClarityAudit(unittest.TestCase):
    def test_paired_strata_and_exact_target_tokens(self):
        report = fixture()
        rows = report["rows"]
        rows[0]["heard"]["cx2"]["whisper"] = ""  # No target on ordinary speech.
        rows[21]["heard"]["cx2"]["whisper"] = "mugs"  # Substrings miss.
        rows[32]["heard"]["cx2"]["whisper"] = "LEAF leaf"  # Count only once.
        rows[-1]["heard"]["teacher"]["ctc"] = ""
        result = audit.summarize(report)
        self.assertEqual((result["seed"], result["draws"]), (421, 2000))
        for group, count, words in (("ordinary", 0, 101), ("stops", 16, 106),
                                    ("fricatives", 16, 102), ("combined", 32, 309)):
            block = result[group]
            self.assertEqual((block["targets"], block["words"]), (count, words))
            self.assertEqual(set(block["paired"]), {"m4", "rp2", "teacher"})
        combined = result["combined"]
        self.assertEqual(combined["values"]["cx2"]["targetMisses"], dict(ctc=16, whisper=1))
        self.assertEqual(combined["values"]["teacher"]["targetMisses"], dict(ctc=1, whisper=0))
        self.assertEqual(result["ordinary"]["values"]["cx2"]["targetMisses"], dict(ctc=0, whisper=0))
        self.assertEqual(result["fricatives"]["values"]["cx2"]["targetMisses"], dict(ctc=0, whisper=0))
        self.assertEqual(combined["paired"]["rp2"]["ctc"]["delta"], 106 / 309)
        # Every stratified resample has exactly one third stop sentences.
        self.assertEqual(combined["teacherGap"]["utmos"], dict(gap=1, ci95=[1, 1]))

    def test_reject_invalid_report_before_scoring(self):
        for change in (
            lambda d: d.update(winner="teacher"), lambda d: d.update(winner="m4"),
            lambda d: d.update(winner="rp2"), lambda d: d.update(winner="x!"),
            lambda d: d["rows"].pop(), lambda d: d["rows"].reverse(),
            lambda d: d["rows"][0].update(index=False),
            lambda d: d["rows"][1].update(set="stops"),
            lambda d: d["rows"][0].update(text=d["rows"][1]["text"]),
            lambda d: d["rows"][0]["heard"].pop("teacher"),
            lambda d: d["rows"][0]["heard"]["m4"].pop("ctc"),
            lambda d: d["rows"][0]["heard"]["rp2"].update(whisper=None),
            lambda d: d["rows"][0]["quality"].update(extra={}),
            lambda d: d["rows"][0]["quality"]["rp2"].update(utmos=True),
            lambda d: d["rows"][0]["quality"]["cx2"].update(utmos=float("nan")),
        ):
            data = fixture()
            change(data)
            with self.assertRaises(ValueError):
                audit.summarize(data)

    def test_reject_drift_in_prompt_or_target_fixtures(self):
        def duplicate(items):
            items[1] = items[0]

        for group, change in (("ordinary", list.pop), ("ordinary", duplicate),
                              ("stops", list.reverse), ("fricatives", duplicate)):
            panel = audit._groups("clarity-panel.json", audit.SETS)
            targets = audit._groups("clarity-targets.json", audit.SETS[1:])
            change(panel[group] if group == "ordinary" else targets[group])
            files = [json.dumps(data).encode() for data in (panel, targets)]
            with patch.object(audit.Path, "read_bytes", side_effect=files):
                with self.assertRaises(ValueError):
                    audit.manifest()
