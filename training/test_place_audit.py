from copy import deepcopy
import unittest

from . import place_audit as audit


def recordings():
    rows = audit.pairs()
    for row in rows:
        names = row.pop("names")
        row["losses"] = {n: [1., 2.] for n in names}
        row["heard"] = {n: dict(ctc=row["target"], whisper="") for n in names}
    return rows


class PlaceAudit(unittest.TestCase):
    def test_sentence_targets_and_fixed_voice(self):
        rows = audit.sentences()
        self.assertEqual(len(rows), 48)
        for i, row in enumerate(rows):
            self.assertEqual((row["index"], row["set"]), (i, ("onset", "coda", "control")[i // 16]))
            self.assertEqual(row.pop("names"), ["pc2", "pc0", "pc1", "sm2", "teacher"])
            row["heard"] = {n: dict(ctc=row["text"][:-1], whisper=row["text"][:-1]) for n in audit.NAMES}
            row["quality"] = {n: dict(utmos=3.) for n in audit.NAMES}
        rows[0]["heard"]["pc2"]["ctc"] = ""
        rows[16]["heard"]["sm2"]["whisper"] = ""
        result = audit.summarize(dict(rows=rows, winner="pc2"))
        self.assertEqual(result["combined"]["targets"], 48)
        self.assertEqual(result["onset"]["values"]["pc2"]["targetMisses"], dict(ctc=1, whisper=0))
        self.assertEqual(result["coda"]["values"]["sm2"]["targetMisses"], dict(ctc=0, whisper=1))
        with self.assertRaises(ValueError):
            audit.summarize(dict(rows=rows, winner="pc0"))

    def test_replication_is_separate_and_uses_the_p_clock(self):
        original = audit.sentences()
        new = audit.sentences(repeat=True)
        self.assertEqual(len(new), 48)
        self.assertFalse({r["text"] for r in original} & {r["text"] for r in new})
        self.assertTrue(all(r["names"] == list(audit.REPEAT) for r in new))
        rows = audit.pairs(repeat=True)
        self.assertTrue(all("clock" not in r for r in audit.pairs()))
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual((a["clock"], b["clock"]), (a["text"], a["text"]))
        for row in rows:
            names = row.pop("names")
            row["losses"] = {n: [1., 2.] for n in names}
            row["heard"] = {n: dict(ctc=row["target"], whisper="") for n in names}
        self.assertEqual(audit.contrasts(rows, repeat=True)["challenger"], "pc3")
        rows[1]["clock"] = rows[1]["text"]
        with self.assertRaises(ValueError):
            audit.contrasts(rows, repeat=True)

    def test_contrast_order_and_repeated_examples(self):
        rows = audit.pairs()
        self.assertEqual(len(rows), 36)
        self.assertEqual([r["index"] for r in rows], list(range(36)))
        self.assertEqual([r["text"] for r in rows[32:]], [
            "Did she leave a tip this time?", "Did she leave a tick this time?",
            "Should I water that palm every morning?", "Should I water that calm every morning?"])
        for i, (p, k) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            self.assertEqual((p["pair"], k["pair"]), (i, i))
            self.assertEqual((p["place"], k["place"]), ("p", "k"))
            self.assertEqual((p["text"], k["text"]), (k["foil"], p["foil"]))
            self.assertEqual(p["names"], list(audit.NAMES))
            self.assertEqual(k["names"], list(audit.NAMES))

    def test_directional_bias_and_ties_stay_out_of_assignment_counts(self):
        rows = recordings()
        for row in rows[:32]:
            if row["place"] == "k":
                row["losses"]["pc2"] = [2., 1.]
                row["heard"]["pc2"] = dict(ctc=row["target"] + "s", whisper=row["target"].upper())
        rows[16]["losses"]["pc0"] = [1., 1.]
        for row in rows[32:]:
            row["losses"]["sm2"] = [2., 1.]
        result = audit.contrasts(rows)
        combined = result["combined"]
        self.assertEqual((combined["pairs"], combined["sentences"]), (16, 32))
        values = combined["values"]["pc2"]
        self.assertEqual((values["matched"], values["ties"], values["both"]), (0, 16, 0))
        self.assertEqual(values["p"], dict(sentences=16, choices=16, choiceTies=0, hits=dict(ctc=16, whisper=0)))
        self.assertEqual(values["k"], dict(sentences=16, choices=0, choiceTies=0, hits=dict(ctc=0, whisper=16)))
        self.assertEqual(combined["paired"]["sm2"]["choice"]["ci95"], [-.5, -.5])
        self.assertEqual(result["coda"]["values"]["pc0"]["p"]["choiceTies"], 1)
        self.assertEqual(result["onset"]["values"]["pc0"]["p"]["choices"], 8)
        self.assertEqual(set(result["anchors"]), {"tip", "palm"})
        for anchor in result["anchors"].values():
            self.assertEqual(anchor["values"]["sm2"]["choices"], 0)
            self.assertEqual(anchor["values"]["pc2"]["both"], 1)
            self.assertNotIn("paired", anchor)

    def test_invalid_fresh_or_anchor_recordings_are_rejected(self):
        rows = recordings()
        for change in (lambda rs: rs.pop(), lambda rs: rs[0].update(place="k"),
                       lambda rs: rs[-1].update(foil="Wrong context."),
                       lambda rs: rs[-2]["heard"].pop("teacher"),
                       lambda rs: rs[-3]["losses"].update(sm2=[0., float("nan")])):
            bad = deepcopy(rows)
            change(bad)
            with self.assertRaises(ValueError):
                audit.contrasts(bad)
