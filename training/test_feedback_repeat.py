from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import feedback_repeat as audit


def recorded():
    rows = audit.sentences()
    for row in rows:
        names = row.pop("names")
        row["heard"] = {n: dict(ctc=row["text"][:-1], whisper=row["text"][:-1]) for n in names}
        row["quality"] = {n: dict(utmos=3.) for n in names}
    return dict(winner="fb2", rows=rows)


class FeedbackRepeat(unittest.TestCase):
    def test_only_open_sentences_interleaved_by_target(self):
        rows, targets = audit._panel()
        self.assertEqual(len(set(targets)), 32)
        self.assertEqual([r["set"] for r in rows], ["neutral", "conversation"] * 32)
        for i, row in enumerate(rows):
            self.assertEqual(set(row), {"set", "index", "text", "names"})
            self.assertEqual(row["names"], ["fb2", "fb1", "sm2", "teacher"])
            self.assertEqual(row["index"], i)
            self.assertIn(targets[i//2], row["text"][:-1].lower().split())

    def test_resample_both_contexts_together(self):
        report = recorded()
        for i, row in enumerate(report["rows"]):
            # Opposing changes cancel for every target in every bootstrap draw.
            name = "fb2" if i % 2 else "sm2"
            row["heard"][name]["whisper"] = "missing"
            row["quality"][name]["utmos"] = 2.
            row["heard"][name]["ctc"] += " extra"
        score = audit.summarize(report)
        both = score["combined"]
        self.assertEqual((both["sentences"], both["uniqueTargets"]), (64, 32))
        self.assertEqual(both["words"], sum(len(r["text"].split()) for r in report["rows"]))
        self.assertEqual(both["values"]["fb2"]["edits"]["ctc"], 32)
        self.assertEqual(both["values"]["fb2"]["bothHits"], dict(whisper=0, ctc=32))
        paired = both["paired"]["sm2"]
        for metric in [paired["ctc"], paired["utmos"], paired["targetHits"]["whisper"]]:
            self.assertEqual((metric["tied"], metric["ci95"]), (32, [0, 0]))
        for group, sign in [("neutral", 1), ("conversation", -1)]:
            hits = score[group]["paired"]["sm2"]["targetHits"]["whisper"]
            self.assertEqual(hits["ci95"], [sign, sign])

    def test_exact_target_hits_and_word_denominators(self):
        report = recorded()
        word = audit._panel()[1][0]
        report["rows"][0]["heard"]["sm2"]["whisper"] = word + "s"
        report["rows"][1]["heard"]["fb2"]["whisper"] = word.upper() + " " + word
        score = audit.summarize(report)["combined"]
        self.assertEqual(score["values"]["sm2"]["targetMisses"]["whisper"], 1)
        self.assertEqual(score["values"]["fb2"]["targetHits"]["whisper"], 64)
        self.assertEqual(score["values"]["sm2"]["bothHits"]["whisper"], 31)
        compare = score["paired"]["sm2"]
        self.assertEqual(compare["targetHits"]["whisper"]["delta"], 1/64)
        self.assertEqual(compare["bothHits"]["whisper"]["delta"], 1/32)
        self.assertEqual(compare["bothHits"]["whisper"]["improved"], 1)

    def test_reject_incomplete_reordered_or_contaminated_results(self):
        report = recorded()
        with self.assertRaises(ValueError):
            audit.summarize(dict(report, winner="fb1"))
        for change in (lambda rs: rs.pop(), lambda rs: rs.reverse(), lambda rs: rs[0].update(index=False),
                       lambda rs: rs[1].update(set="neutral"), lambda rs: rs[2].update(losses={}),
                       lambda rs: rs[3].update(alternatives=[]), lambda rs: rs[4]["heard"].pop("teacher"),
                       lambda rs: rs[5]["heard"]["fb2"].pop("ctc"),
                       lambda rs: rs[6]["quality"]["fb2"].update(utmos=float("nan"))):
            rows = deepcopy(report["rows"])
            change(rows)
            with self.assertRaises(ValueError):
                audit.summarize(dict(report, rows=rows))

    def test_reject_repeated_target_or_missing_context(self):
        items = json.loads(Path(__file__).with_name("feedback-repeat.json").read_bytes())
        for change in (lambda rs: rs.pop(), lambda rs: rs[0].update(rs[1]),
                       lambda rs: rs[1].pop("neutral"), lambda rs: rs[2].update(neutral=rs[3]["neutral"])):
            rows = deepcopy(items)
            change(rows)
            with patch.object(Path, "read_bytes", return_value=json.dumps(rows).encode()):
                with self.assertRaises(ValueError):
                    audit.sentences()
