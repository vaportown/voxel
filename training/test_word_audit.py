import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import word_audit as audit


def fixture():
    rows = []
    for index, (group, text) in enumerate(audit.manifest()):
        names = ("sx1", *audit.CONTROLS)
        heard = {n: dict(ctc=text[:-1], whisper=text[:-1].upper()) for n in names}
        quality = {n: dict(utmos=4) for n in names}
        if group == "stops":
            heard["sx1"]["ctc"] = ""
            quality["sx1"]["utmos"] = 1
        rows.append(dict(index=index, set=group, text=text, heard=heard, quality=quality))
    return dict(winner="sx1", rows=rows)


class WordAudit(unittest.TestCase):
    def test_all_three_groups_count_exact_target_tokens(self):
        report = fixture()
        rows = report["rows"]
        first = rows[0]["text"].split()[0]
        rows[0]["heard"]["sx1"]["whisper"] = first + "s"
        rows[1]["heard"]["sx1"]["whisper"] = (rows[1]["text"].split()[0] + " ") * 2
        rows[-1]["heard"]["teacher"]["ctc"] = ""
        result = audit.summarize(report)
        self.assertEqual((result["seed"], result["draws"]), (421, 2000))
        for group, count, words in (("ordinary", 16, 102), ("stops", 16, 99),
                                    ("polysyllables", 16, 89), ("combined", 48, 290)):
            block = result[group]
            self.assertEqual((block["targets"], block["words"]), (count, words))
            self.assertEqual(set(block["paired"]), {"sm2", "rp2", "teacher"})
        combined = result["combined"]
        self.assertEqual(combined["values"]["sx1"]["targetMisses"], dict(ctc=16, whisper=1))
        self.assertEqual(combined["values"]["teacher"]["targetMisses"], dict(ctc=1, whisper=0))
        self.assertEqual(result["ordinary"]["values"]["sx1"]["targetMisses"], dict(ctc=0, whisper=1))
        self.assertEqual(combined["paired"]["sm2"]["ctc"]["delta"], 99 / 290)
        self.assertEqual(combined["teacherGap"]["utmos"], dict(gap=1, ci95=[1, 1]))

    def test_require_the_declared_controls_and_prompt_order(self):
        for change in (
            lambda d: d.update(winner="sm2"),
            lambda d: d["rows"].pop(),
            lambda d: d["rows"].reverse(),
            lambda d: d["rows"][0].update(set="stops"),
            lambda d: d["rows"][-1].update(text=d["rows"][0]["text"]),
            lambda d: d["rows"][1]["heard"].pop("rp2"),
            lambda d: d["rows"][2]["quality"]["sm2"].update(utmos=float("nan")),
        ):
            report = fixture()
            change(report)
            with self.assertRaises(ValueError):
                audit.summarize(report)

    def test_reject_missing_duplicate_or_mislabelled_targets(self):
        for change in (
            lambda rows: rows.pop(),
            lambda rows: rows[0].pop("target"),
            lambda rows: rows[0].update(target=rows[1]["target"]),
            lambda rows: rows[0].update(target="absent"),
            lambda rows: rows[0].update(text="Invalid."),
            lambda rows: rows[0].update(text=rows[1]["text"]),
            lambda rows: rows[0].update(text=rows[0]["text"][:-1] + " " + rows[1]["target"] + "."),
        ):
            groups = json.loads(Path(__file__).with_name("transfer-words.json").read_bytes())
            change(groups["ordinary"])
            with patch.object(Path, "read_bytes", return_value=json.dumps(groups).encode()):
                with self.assertRaises(ValueError):
                    audit.manifest()
