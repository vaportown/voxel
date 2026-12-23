import unittest

from . import shape_audit as audit


def fixture():
    rows = []
    for i, (group, text) in enumerate(audit.manifest()):
        names = (*audit.CONTROLS, "Q7ab")
        heard = {n: dict(ctc=text[:-1], whisper="  " + text[:-1].upper()) for n in names}
        quality = {n: dict(utmos=4) for n in names}
        if group == "difficult":
            heard["Q7ab"]["ctc"] = ""
            quality["Q7ab"]["utmos"] = 2
        rows.append(dict(index=i, set=group, text=text, quality=quality, heard=heard))
    return dict(winner="Q7ab", rows=rows)


class ShapeAudit(unittest.TestCase):
    def test_paired_draws_and_teacher_gap(self):
        report = audit.summarize(fixture())
        combined = report["combined"]
        self.assertEqual((report["seed"], report["draws"]), (421, 2000))
        self.assertEqual(set(combined["paired"]), {"m4", "n5", "teacher"})
        self.assertEqual(combined["teacherGap"]["utmos"], dict(gap=1, ci95=[1, 1]))
        self.assertEqual(combined["teacherGap"]["whisper"], dict(gap=0, ci95=[0, 0]))
        ctc = combined["paired"]["m4"]["ctc"]
        self.assertEqual(ctc["delta"], report["difficult"]["words"] / combined["words"])
        self.assertEqual((ctc["improved"], ctc["tied"], ctc["regressed"]), (0, 24, 24))
        self.assertTrue(report["ordinary"]["atTeacherUpperBounds"])
        self.assertFalse(report["difficult"]["atTeacherPointEstimates"])

    def test_second_panel_has_distinct_prompts_and_controls(self):
        report = fixture()
        for (group, text), row in zip(audit.manifest(True), report["rows"], strict=True):
            row.update(set=group, text=text)
            for field in ("heard", "quality"):
                row[field]["k4"] = row[field].pop("n5")
        with self.assertRaises(ValueError):
            audit.summarize(report)
        paired = audit.summarize(report, True)["combined"]["paired"]
        self.assertEqual(set(paired), {"m4", "k4", "teacher"})

    def test_rejects_mismatches_before_scoring(self):
        for change in (
            lambda r: r.update(winner="m4"), lambda r: r.update(winner="n5"),
            lambda r: r.update(winner="a"), lambda r: r.update(winner="a2a2a"),
            lambda r: r.update(winner="z-3"), lambda r: r["rows"].pop(),
            lambda r: r["rows"].reverse(), lambda r: r["rows"][0].update(index=False),
            lambda r: r["rows"][3].update(set="develop"),
            lambda r: r["rows"][1].update(text=r["rows"][0]["text"]),
            lambda r: r["rows"][0]["quality"].pop("teacher"),
            lambda r: r["rows"][0]["heard"].update(d2={}),
            lambda r: r["rows"][0]["heard"]["m4"].pop("ctc"),
            lambda r: r["rows"][0]["heard"]["n5"].update(whisper=None),
            lambda r: r["rows"][0]["quality"]["Q7ab"].update(utmos=True),
            lambda r: r["rows"][0]["quality"]["teacher"].update(utmos=float("nan")),
        ):
            data = fixture()
            change(data)
            with self.assertRaises(ValueError):
                audit.summarize(data)
