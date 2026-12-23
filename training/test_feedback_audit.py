from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import feedback_audit as audit, listening_decode, sweep


def recorded():
    rows = audit.sentences()
    for row in rows:
        names = row.pop("names")
        row["heard"] = {n: dict(ctc=row["text"][:-1].lower(), whisper=row["text"][:-1]) for n in names}
        row["quality"] = {n: dict(utmos=3., equalEdges=3.) for n in names}
        row["audio"] = {n: dict(ms=1., rms=.2, peak=.4, rail=0) for n in names[:-1]}
        if row["set"] == "p":
            row["losses"] = {n: [1., 3., 4., 5.] for n in names}
    return dict(winner="fb1", rows=rows)


class FeedbackAudit(unittest.TestCase):
    def test_pins_cover_the_model_and_training_identity(self):
        model = b"{}"
        digest = sha256(model).hexdigest()
        expected = dict(sha256=digest, run="17", commit="abc")
        with patch.multiple(audit, MODEL=digest, RUN="17", COMMIT="abc"):
            def verify(data, report):
                with patch.object(Path, "read_bytes", side_effect=[json.dumps(report).encode(), data]):
                    return audit.verify()
            self.assertEqual(verify(model, expected), digest)
            with self.assertRaises(ValueError):
                verify(b'{"changed":true}', expected)
            for key in expected:
                with self.assertRaises(ValueError):
                    verify(model, {**expected, key: "wrong"})

    def test_only_the_initial_of_the_matched_word_changes(self):
        cases, targets = audit._panel()
        self.assertEqual([r["set"] for r in cases], ["p"] * 32 + ["control"] * 16)
        train = json.loads(Path(__file__).with_name("feedback-train.json").read_bytes())
        used = {word for group in train for word in group["words"]}
        self.assertTrue(used.isdisjoint(targets))
        for i, (row, target) in enumerate(zip(cases, targets, strict=True)):
            self.assertEqual(row["names"], ["fb1", "fb0", "fb2", "sm2", "teacher"])
            self.assertEqual(row["index"], i)
            if row["set"] == "control":
                self.assertNotIn("alternatives", row)
                continue
            self.assertEqual(row["alternatives"][0], row["text"])
            original = row["text"][:-1].lower().split()
            j = original.index(target)
            labels = listening_decode.labels(row)
            for letter, label in zip("ptkg", labels, strict=True):
                expected = original.copy()
                expected[j] = letter + target[1:]
                self.assertNotIn(expected[j], used)
                self.assertEqual(label, "|".join(expected).upper())

    def test_collector_accepts_four_losses_only_on_generalization_rows(self):
        rows = recorded()["rows"]
        cases = audit.sentences()
        for case, row in zip(cases, rows, strict=True):
            sweep.check_row(case, row, "fresh")
        rows[0]["losses"]["fb0"].pop()
        with self.assertRaises(ValueError):
            sweep.check_row(cases[0], rows[0], "fresh")

    def test_target_rates_use_the_same_paired_strata_as_word_error(self):
        report = recorded()
        rows, targets = report["rows"], audit._panel()[1]
        for row in rows[:32]:
            row["heard"]["sm2"]["ctc"] = ""
            row["quality"]["fb1"]["utmos"] = 4.
        rows[0]["heard"]["fb1"]["whisper"] = targets[0] + "s"
        rows[1]["heard"]["fb1"]["whisper"] = (targets[1].upper() + " ") * 2
        result = audit.summarize(report)
        self.assertEqual(result["p"]["values"]["fb1"]["targetHits"], dict(ctc=32, whisper=31))
        self.assertEqual(result["combined"]["values"]["fb1"]["targetMisses"], dict(ctc=0, whisper=1))
        for key, value in (("combined", 2/3), ("p", 1), ("control", 0)):
            stats = result[key]["paired"]["sm2"]
            self.assertAlmostEqual(stats["utmos"]["delta"], value)
            changes = stats["targetHits"]["ctc"]
            self.assertEqual(changes["delta"], value)
            for bound in changes["ci95"]:
                self.assertAlmostEqual(bound, value)
        stats = result["p"]["paired"]["sm2"]
        self.assertEqual(stats["ctc"]["ci95"], [-1., -1.])
        self.assertEqual(stats["targetHits"]["whisper"]["delta"], -1/32)
        self.assertEqual(stats["targetHits"]["whisper"]["regressed"], 1)

    def test_secondary_choices_cannot_change_open_transcripts(self):
        report = recorded()
        rows = report["rows"]
        rows[0]["losses"]["fb1"] = [4., 5., 1., 6.]
        rows[1]["losses"]["fb1"] = [2., 2., 5., 6.]
        rows[2]["losses"]["fb1"] = [1., 6., 7., 8.]
        result = audit.summarize(report)
        self.assertEqual(result["p"]["values"]["fb1"]["edits"], dict(ctc=0, whisper=0))
        diagnostic = result["diagnostic"]
        self.assertEqual((diagnostic["order"], diagnostic["sentences"]), (list("ptkg"), 32))
        value = diagnostic["values"]["fb1"]
        self.assertEqual(value["choices"], 30)
        self.assertEqual(value["choiceTies"], 1)
        self.assertEqual(value["confusion"], dict(p=30, k=1, tie=1))
        self.assertEqual(diagnostic["paired"]["sm2"]["margin"],
                         dict(median=0, improved=1, tied=29, regressed=2))

    def test_incomplete_reordered_or_contaminated_rows_fail(self):
        report = recorded()
        with self.assertRaises(ValueError):
            audit.summarize(dict(report, winner="fb0"))
        for change in (lambda rs: rs.pop(), lambda rs: rs.reverse(), lambda rs: rs[0].update(index=False),
                       lambda rs: rs[0]["alternatives"].reverse(), lambda rs: rs[2]["heard"].pop("teacher"),
                       lambda rs: rs[-1].update(losses={}), lambda rs: rs[0].pop("losses"),
                       lambda rs: rs[0]["losses"]["fb0"].pop(), lambda rs: rs[0]["losses"].pop("sm2"),
                       lambda rs: rs[0]["losses"].update(fb2=[1., 2., 3., float("nan")]),
                       lambda rs: rs[3]["quality"]["fb0"].update(utmos=True)):
            copy = deepcopy(report)
            change(copy["rows"])
            with self.assertRaises(ValueError):
                audit.summarize(copy)
