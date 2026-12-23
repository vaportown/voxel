import unittest

from . import bar_audit, listening


NAMES = ["candidate", "sm2", "teacher"]


def fixture():
    rows = bar_audit.cases(NAMES)
    for row in rows:
        row.pop("names")
        row["losses"] = {n: [2., 5.] for n in NAMES}
        row["heard"] = {n: dict(ctc=row["target"], whisper="") for n in NAMES}
    return rows


class BarAudit(unittest.TestCase):
    def test_contexts_match_and_target_order_does_not_determine_voicing(self):
        rows = bar_audit.cases(NAMES)
        self.assertEqual(len({r["text"] for r in rows}), 48)
        self.assertEqual(len(rows), 48)
        voiced = {"zoo", "zone", "zag", "zing", "vault", "vast", "veil", "vat", "thy"}
        for i, r in enumerate(rows):
            self.assertEqual(r["names"], NAMES)
            self.assertEqual(r["set"], "listening")
            self.assertEqual(r["index"], i)
            self.assertEqual(r["pair"], i // 2)
            self.assertEqual(r["group"], bar_audit.GROUPS[i // 16])
            self.assertEqual(r["context"], "vowel" if i % 4 < 2 else "stop")
            self.assertEqual(r["voicing"], "voiced" if r["target"] in voiced else "unvoiced")
            self.assertEqual(r["foil"], rows[i ^ 1]["text"])
            self.assertEqual(r["target"], rows[i ^ 2]["target"])
        with self.assertRaises(ValueError):
            bar_audit.cases(["same", "same"])
        self.assertEqual(len({r["target"] for r in listening.cases(NAMES)}), 64)

    def test_errors_after_stops_stay_visible_even_with_perfect_joint_assignment(self):
        rows = fixture()
        for r in rows:
            r["losses"]["sm2"] = [1., 1.]
            if r["context"] == "stop" and r["voicing"] == "voiced":
                r["losses"]["candidate"] = [4., 2.]
                r["heard"]["candidate"] = dict(ctc=r["target"] + "s", whisper=r["target"].upper())
        data = bar_audit.summarize(rows, NAMES)
        total = data["combined"]
        self.assertEqual((total["pairs"], total["lexicalPairs"], total["sentences"]), (24, 9, 48))
        self.assertNotIn("paired", total)
        self.assertEqual(total["values"]["sm2"]["ties"], 24)
        self.assertEqual(total["values"]["sm2"]["choiceTies"], 48)
        scores = total["values"]["candidate"]
        self.assertEqual((scores["matched"], scores["both"], scores["choices"]), (24, 12, 36))
        self.assertEqual(scores["hits"], dict(ctc=36, whisper=12))
        self.assertEqual(scores["voiced"]["meanMargin"], .5)
        self.assertEqual(data["stop"]["values"]["candidate"]["unvoiced"]["choices"], 12)
        self.assertEqual(data["vowel"]["values"]["candidate"]["voiced"]["choices"], 12)
        for group in bar_audit.GROUPS:
            self.assertEqual(data[group]["lexicalPairs"], 1 if group == "th" else 4)
            block = data[group]["stop"]
            self.assertEqual(block["pairs"], 4)
            self.assertEqual(block["values"]["candidate"]["voiced"],
                             dict(choices=0, choiceTies=0, meanMargin=-2., hits=dict(ctc=0, whisper=4)))
            self.assertEqual(block["values"]["teacher"]["both"], 4)

    def test_require_complete_rows_in_context_order_and_valid_decodes(self):
        rows = fixture()
        for invalid in (rows[:-1], rows[::-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                bar_audit.summarize(invalid, NAMES)
        for update in (dict(voicing="voiced"), dict(context="stop"), dict(pair=False),
                       dict(losses={}), dict(heard={}), dict(foil="Another sentence.")):
            with self.assertRaises(ValueError):
                bar_audit.summarize([{**rows[0], **update}, *rows[1:]], NAMES)
        rows[0]["losses"]["candidate"] = [float("nan"), 0]
        with self.assertRaises(ValueError):
            bar_audit.summarize(rows, NAMES)
