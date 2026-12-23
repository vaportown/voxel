from copy import deepcopy
import unittest

from . import labial_audit as audit


def recordings():
    rows = audit.pairs()
    for row in rows:
        names = row.pop("names")
        row["losses"] = {n: [1., 2.] for n in names}
        row["heard"] = {n: dict(ctc=row["target"], whisper="") for n in names}
    return rows


class LabialAudit(unittest.TestCase):
    def test_fresh_words_and_fixed_candidate(self):
        rows = audit.sentences()
        self.assertEqual(len(rows), 48)
        for i, row in enumerate(rows):
            self.assertEqual((row["index"], row["set"]), (i, ("onset", "coda", "control")[i // 16]))
            self.assertEqual(row.pop("names"), ["pv1", "pv0", "pv2", "sm2", "teacher"])
            row["heard"] = {n: dict(ctc=row["text"][:-1], whisper=row["text"][:-1]) for n in audit.NAMES}
            row["quality"] = {n: dict(utmos=3.) for n in audit.NAMES}
        rows[0]["heard"]["pv1"]["ctc"] = ""
        rows[16]["heard"]["pv0"]["whisper"] = ""
        result = audit.summarize(dict(rows=rows, winner="pv1"))
        self.assertEqual(result["combined"]["targets"], 48)
        self.assertEqual(result["onset"]["values"]["pv1"]["targetMisses"], dict(ctc=1, whisper=0))
        self.assertEqual(result["coda"]["values"]["pv0"]["targetMisses"], dict(ctc=0, whisper=1))
        self.assertEqual(result["control"]["values"]["pv1"]["targetMisses"], dict(ctc=0, whisper=0))
        with self.assertRaises(ValueError):
            audit.summarize(dict(rows=rows, winner="pv2"))

    def test_only_fresh_pairs_with_independent_timing(self):
        rows = audit.pairs()
        self.assertEqual(len(rows), 32)
        self.assertFalse(any("clock" in r for r in rows))
        self.assertFalse({r["target"] for r in rows} & set(audit._panel()[1]))
        for i, (p, other) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            self.assertEqual((p["pair"], other["pair"]), (i, i))
            self.assertEqual((p["place"], other["place"]), ("p", p["contrast"]))
            self.assertEqual(p["contrast"], other["contrast"])
            self.assertEqual((p["text"], other["text"]), (other["foil"], p["foil"]))
            self.assertEqual(p["names"], list(audit.NAMES))
            self.assertEqual(other["names"], list(audit.NAMES))

    def test_fixed_spelling_preference_ties_and_exact_foil_hits(self):
        rows = recordings()
        for p, other in zip(rows[::2], rows[1::2], strict=True):
            other["losses"]["pv1"] = [2., 1.]
            other["heard"]["pv1"] = dict(ctc=p["target"].upper(), whisper=other["target"] + "s")
        rows[0]["heard"]["pv1"] = dict(ctc="pace base", whisper="base")
        rows[16]["losses"]["pv0"] = [1., 1.]
        report = audit.contrasts(rows)
        combined = report["combined"]
        self.assertEqual((combined["pairs"], combined["sentences"]), (16, 32))
        values = combined["values"]["pv1"]
        self.assertEqual((values["matched"], values["ties"], values["both"]), (0, 16, 0))
        self.assertEqual(values["p"]["choices"], 16)
        self.assertEqual(values["foil"]["choices"], 0)
        self.assertEqual(values["foil"]["hits"], dict(ctc=0, whisper=0))
        self.assertEqual(values["foil"]["foilOnly"], dict(ctc=16, whisper=0))
        self.assertEqual(combined["paired"]["sm2"]["choice"]["ci95"], [-.5, -.5])
        self.assertEqual({k: b["pairs"] for k, b in combined["byFoil"].items()}, dict(b=5, t=6, k=5))
        b = report["onset"]["byFoil"]["b"]["values"]["pv1"]
        self.assertEqual((b["matched"], b["ties"], b["both"]), (0, 3, 0))
        self.assertEqual(b["p"]["foilOnly"], dict(ctc=0, whisper=1))
        k = report["coda"]["byFoil"]["k"]["values"]["pv0"]
        self.assertEqual((k["matched"], k["ties"], k["both"]), (3, 0, 2))
        self.assertEqual(k["p"]["choiceTies"], 1)
        self.assertEqual(k["foil"]["hits"], dict(ctc=3, whisper=0))

    def test_margin_is_paired_by_word_even_when_choices_do_not_flip(self):
        rows = recordings()
        for p, foil in zip(rows[::2], rows[1::2], strict=True):
            p["losses"]["pv1"] = [1., 2.5]
            p["losses"]["pv0"] = [1., 3.]
            foil["losses"]["pv1"] = [1., 17.]
        block = audit.contrasts(rows)["combined"]
        self.assertEqual(block["values"]["pv1"]["choices"], 32)
        self.assertEqual(block["pMarginChange"]["sm2"], dict(median=.5, improved=16, regressed=0))
        self.assertEqual(block["pMarginChange"]["pv0"], dict(median=-.5, improved=0, regressed=16))

    def test_invalid_rows_are_rejected(self):
        rows = recordings()
        for change in (lambda rs: rs.pop(), lambda rs: rs[0].update(place="b"),
                       lambda rs: rs[2].update(contrast="k"), lambda rs: rs[3].update(clock=rs[2]["text"]),
                       lambda rs: rs[-1].update(foil="Wrong context."),
                       lambda rs: rs[-2]["heard"].pop("teacher"),
                       lambda rs: rs[-3]["losses"].update(sm2=[0., float("nan")])):
            bad = deepcopy(rows)
            change(bad)
            with self.assertRaises(ValueError):
                audit.contrasts(bad)
