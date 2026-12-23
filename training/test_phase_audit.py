import unittest

from . import phase_audit as audit


def fixture(winner="n5"):
    rows = []
    for i, (group, text) in enumerate(audit.manifest()):
        names = {winner, "n5", *audit.CONTROLS}
        heard = {n: {e: text[:-1].lower() for e in audit.ENGINES} for n in names}
        quality = {n: dict(utmos=4) for n in names}
        if group == "difficult":
            quality[winner]["utmos"] = 2
            heard[winner]["ctc"] = ""
        rows.append(dict(text=text, index=i, set=group, heard=heard, quality=quality))
    return dict(winner=winner, rows=rows)


class PhaseAudit(unittest.TestCase):
    def test_combined_draws_retain_each_stratum_and_wer_uses_words(self):
        result = audit.summarize(fixture("n0"))
        combined = result["combined"]
        self.assertIn("n5", combined["paired"])
        self.assertEqual(combined["teacherGap"]["utmos"], dict(gap=1, ci95=[1, 1]))
        ctc = combined["paired"]["teacher"]["ctc"]
        self.assertEqual(ctc["delta"], result["difficult"]["words"] / combined["words"])
        self.assertEqual((ctc["improved"], ctc["tied"], ctc["regressed"]), (0, 24, 24))
        self.assertEqual(combined["paired"]["teacher"]["whisper"]["ci95"], [0, 0])
        self.assertFalse(combined["atTeacherPointEstimates"])
        self.assertTrue(result["ordinary"]["atTeacherUpperBounds"])

    def test_malformed_or_leaked_rows_fail_before_resampling(self):
        for change in (
            lambda r: r.update(winner="teacher"), lambda r: r["rows"].pop(),
            lambda r: r["rows"].reverse(), lambda r: r["rows"][0].update(index=False),
            lambda r: r["rows"][4].update(set="develop"),
            lambda r: r["rows"][0].update(text=r["rows"][1]["text"]),
            lambda r: r["rows"][0]["heard"].pop("d2"),
            lambda r: r["rows"][0]["quality"].pop("teacher"),
            lambda r: r["rows"][0]["heard"]["incumbent"].pop("ctc"),
            lambda r: r["rows"][0]["heard"]["n5"].update(ctc=None),
            lambda r: r["rows"][0]["quality"]["n5"].update(utmos=float("nan")),
            lambda r: r["rows"][0]["quality"]["n5"].update(utmos=True),
        ):
            report = fixture()
            change(report)
            with self.assertRaises(ValueError):
                audit.summarize(report)
