from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import field_audit as audit


def recorded(second=False):
    rows = audit.sentences(second)
    for row in rows:
        names = row.pop("names")
        text = row["text"][:-1].lower()
        row["heard"] = {n: dict(ctc=text, whisper=text) for n in names}
        row["quality"] = {n: dict(utmos=3., equalEdges=3.) for n in names}
    return dict(winner=names[0], rows=rows)


class FieldAudit(unittest.TestCase):
    def test_model_bytes_and_report_identity(self):
        model = b'{"version":1}'
        digest = sha256(model).hexdigest()
        expected = dict(run="17", commit="abc", sha256=digest)
        with patch.multiple(audit, MODEL=digest, RUN="17", COMMIT="abc"):
            def verify(data, report):
                with patch.object(Path, "read_bytes", side_effect=[json.dumps(report).encode(), data]):
                    return audit.verify()
            self.assertEqual(verify(model, expected), digest)
            with self.assertRaises(ValueError):
                verify(b"{}", expected)
            for key in expected:
                with self.assertRaises(ValueError):
                    verify(model, {**expected, key: "other"})

    def test_no_prompt_or_extra_condition_crosses_panels(self):
        seen = set()
        for second, names in [(False, audit.NAMES), (True, audit.SECOND)]:
            rows = audit.sentences(second)
            self.assertEqual([r["set"] for r in rows], ["ordinary"] * 24 + ["transitions"] * 24)
            for i, row in enumerate(rows):
                self.assertEqual(set(row), {"index", "text", "set", "names"})
                self.assertEqual((row["index"], row["names"]), (i, list(names)))
                seen.add(row["text"][:-1].lower())
        self.assertEqual(len(seen), 96)
        panels = json.loads(Path(__file__).with_name("field-lines.json").read_bytes())
        panels["second"]["ordinary"][0] = panels["first"]["transitions"][4]
        with patch.object(Path, "read_bytes", return_value=json.dumps(panels).encode()):
            with self.assertRaises(ValueError):
                audit.sentences()

    @patch.object(audit.phase, "DRAWS", 80)
    def test_paired_deltas_resample_both_groups_and_use_word_counts(self):
        report = recorded()
        primary = report["winner"]
        for row in report["rows"]:
            row["heard"]["sm2"]["ctc"] = ""
            row["quality"]["teacher"] = dict(utmos=5., equalEdges=4.)
            if row["set"] == "transitions":
                row["heard"][primary]["ctc"] = ""
                row["quality"][primary] = dict(utmos=4., equalEdges=2.)
        results = audit.summarize(report)
        all_rows, ordinary, hard = (results[key] for key in ("combined", *audit.GROUPS))
        self.assertEqual(all_rows["words"], sum(len(r["text"].split()) for r in report["rows"]))
        self.assertEqual(all_rows["values"][primary]["edits"]["ctc"], hard["words"])
        self.assertEqual(all_rows["values"][primary]["ctc"], hard["words"]/all_rows["words"])
        paired = all_rows["paired"]["sm2"]
        self.assertAlmostEqual(paired["ctc"]["delta"], -ordinary["words"]/all_rows["words"])
        self.assertEqual(ordinary["paired"]["sm2"]["ctc"]["ci95"], [-1., -1.])
        self.assertEqual(paired["utmos"]["ci95"], [.5, .5])
        self.assertEqual(paired["equalEdges"]["ci95"], [-.5, -.5])
        self.assertEqual(all_rows["values"][primary]["equalEdges"], 2.5)
        self.assertEqual(all_rows["teacherGap"]["equalEdges"], dict(gap=1.5, ci95=[1.5, 1.5]))
        closure = all_rows["gapClosure"]
        self.assertEqual((closure["utmos"], closure["equalEdges"]), (.25, -.5))
        self.assertAlmostEqual(closure["ctc"], ordinary["words"]/all_rows["words"])
        self.assertIsNone(closure["whisper"])

    @patch.object(audit.phase, "DRAWS", 80)
    def test_second_compares_only_frozen_voices_and_keeps_signed_changes(self):
        report = recorded(True)
        for row in report["rows"]:
            row["quality"]["teacher"]["utmos"] = 2.
            row["heard"]["sm2"]["whisper"] += " extra"
            row["heard"][report["winner"]]["whisper"] += " extra extra"
        result = audit.summarize(report, second=True)["combined"]
        self.assertEqual(tuple(result["values"]), audit.SECOND)
        self.assertIsNone(result["gapClosure"]["utmos"])
        self.assertEqual(result["gapClosure"]["whisper"], -1.)
        self.assertEqual(result["paired"]["sm2"]["whisper"]["regressed"], 48)

    def test_invalid_quality_forced_labels_and_reordered_rows_fail(self):
        report = recorded()
        with self.assertRaises(ValueError):
            audit.summarize(dict(report, winner="sm2"))
        with self.assertRaises(ValueError):
            audit.summarize(report, second=True)
        for change in (lambda rs: rs.pop(), lambda rs: rs.reverse(), lambda rs: rs[0].update(index=False),
                       lambda rs: rs[0].update(set="transitions"), lambda rs: rs[1].update(text=rs[0]["text"]),
                       lambda rs: rs[2].update(alternatives=[]), lambda rs: rs[3].update(costs=[]),
                       lambda rs: rs[4].update(losses={}), lambda rs: rs[5]["heard"]["sm2"].pop("ctc"),
                       lambda rs: rs[6]["quality"]["teacher"].pop("equalEdges"),
                       lambda rs: rs[7]["quality"]["sm2"].update(utmos=float("nan")),
                       lambda rs: rs[8]["quality"]["sm2"].update(equalEdges=True)):
            copy = deepcopy(report)
            change(copy["rows"])
            with self.assertRaises(ValueError):
                audit.summarize(copy)
