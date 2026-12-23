import unittest
from unittest.mock import patch

from . import listening


NAMES = ["experiment", "sm2", "teacher"]


def fixture():
    rows = listening.cases(NAMES)
    for r in rows:
        r.pop("names")
        r["losses"] = {n: [2., 3.] for n in NAMES}
        r["heard"] = {n: dict(ctc=r["text"][:-1].lower(), whisper="") for n in NAMES}
    return rows


class Listening(unittest.TestCase):
    def test_word_assignments_reverse_and_keep_the_same_context(self):
        rows = listening.cases(NAMES)
        self.assertEqual(len(rows), 64)
        self.assertEqual(len({r["target"] for r in rows}), 64)
        for i in range(32):
            a, b = rows[2*i:2*i+2]
            self.assertEqual([a["index"], b["index"]], [2*i, 2*i+1])
            self.assertEqual([a["pair"], b["pair"]], [i, i])
            self.assertEqual(a["names"], NAMES)
            self.assertEqual(a["group"], listening.GROUPS[i // 8])
            self.assertEqual(a["group"], b["group"])
            self.assertEqual((a["text"], b["text"]), (b["foil"], a["foil"]))
            left, right = a["text"][:-1].split(), b["text"][:-1].split()
            changes = [(x, y) for x, y in zip(left, right, strict=True) if x != y]
            self.assertEqual(changes, [(a["target"], b["target"])])

    @patch.object(listening, "DRAWS", 100)
    def test_spelling_bias_cancels_and_ties_keep_half_credit(self):
        rows = fixture()
        for i, r in enumerate(rows):
            # The first spelling always wins. Only the experiment has
            # evidence for the second word on its own audio.
            r["losses"]["experiment"] = [1., 9.] if i % 2 == 0 else [8., 1.]
            r["losses"]["sm2"] = [1., 9.] if i % 2 == 0 else [9., 1.]
            r["losses"]["teacher"] = [5., 5.]
            r["heard"]["experiment"]["whisper"] = r["target"] + "s"
        data = listening.summarize(rows, NAMES)
        stats = data["combined"]["values"]
        self.assertEqual(stats["experiment"]["choices"], 32)
        self.assertEqual(stats["experiment"]["matched"], 32)
        self.assertEqual(stats["experiment"]["both"], 0)
        self.assertEqual(stats["experiment"]["hits"], dict(ctc=64, whisper=0))
        self.assertEqual(stats["sm2"]["ties"], 32)
        self.assertEqual(stats["sm2"]["rates"]["assignment"], .5)
        self.assertEqual(stats["teacher"]["choiceTies"], 64)
        self.assertEqual(stats["teacher"]["rates"]["choice"], .5)
        self.assertEqual(data["combined"]["paired"]["sm2"]["assignment"]["ci95"], [.5, .5])

    @patch.object(listening, "DRAWS", 100)
    def test_bootstrap_keeps_both_versions_in_each_draw(self):
        rows = fixture()
        for i, r in enumerate(rows[:16]):
            if i % 2:
                r["heard"]["experiment"]["ctc"] = ""
            r["losses"]["experiment"] = [4., 2.]
        data = listening.summarize(rows, NAMES)
        self.assertEqual(data["onsetStops"]["paired"]["teacher"]["ctc"]["ci95"], [-.5, -.5])
        self.assertEqual(data["combined"]["paired"]["sm2"]["ctc"]["ci95"], [-.125, -.125])
        self.assertEqual(data["combined"]["paired"]["sm2"]["assignment"]["delta"], -.25)
        self.assertEqual(data["codaStops"]["values"]["experiment"]["both"], 8)
        self.assertEqual(data, listening.summarize(rows, NAMES))

    def test_rejects_incomplete_or_mismatched_results(self):
        rows = fixture()
        for invalid in (rows[:-1], rows[::-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                listening.summarize(invalid, NAMES)
        for mutation in [dict(pair=False), dict(foil="Different words."), dict(heard={}),
                         dict(losses={}), dict(target="different")]:
            with self.assertRaises(ValueError):
                listening.summarize([{**rows[0], **mutation}, *rows[1:]], NAMES)
        for losses in ([1], [1, 2, 3], [1, float("nan")], [1, float("inf")], [1, -1], [True, 0]):
            rows[0]["losses"]["sm2"] = losses
            with self.assertRaises(ValueError):
                listening.summarize(rows, NAMES)
