from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import listening_decode, sweep, vot_audit as audit


def recorded(rows):
    for row in rows:
        names = row.pop("names")
        row["heard"] = {n: dict(ctc=row["text"][:-1], whisper=row["text"][:-1].lower()) for n in names}
        row["quality"] = {n: dict(utmos=3., equalEdges=3.) for n in names}
        if row["set"] == "listening":
            row["losses"] = {n: [1. if s == row["stop"] else 3. for s in audit.STOPS] for n in names}
    return rows


class VotAudit(unittest.TestCase):
    def test_later_panel_is_independent_and_keeps_its_own_voice_order(self):
        earlier = audit._panel()[1]
        prompts, words = audit._panel(later=True)
        self.assertEqual(len(set(words)), 24)
        self.assertTrue(set(words).isdisjoint(earlier))
        self.assertEqual(prompts, sweep.shape_check.confirm_cases("lt1", flow="votlate"))
        rows = recorded(prompts)
        rows[0]["heard"]["lt1"]["ctc"] = ""
        result = audit.summarize(dict(winner="lt1", rows=rows), later=True)["combined"]
        self.assertEqual(result["targets"], 24)
        self.assertEqual(list(result["values"]), list(audit.LATER))
        self.assertEqual(result["values"]["lt1"]["targetMisses"]["ctc"], 1)
        with self.assertRaises(ValueError):
            audit.summarize(dict(winner="vt1", rows=rows))

    def test_verify_rejects_changed_model_or_validation_count(self):
        model = b"{}"
        digest = sha256(model).hexdigest()
        report = dict(sha256=digest, run="1", commit="abc", tokens=135, validation=dict(tokens=45))
        with patch.multiple(audit, MODEL=digest, RUN="1", COMMIT="abc"):
            def verify(data):
                with patch.object(Path, "read_bytes", side_effect=[json.dumps(report).encode(), data]):
                    return audit.verify()
            self.assertEqual(verify(model), digest)
            with self.assertRaises(ValueError):
                verify(b'{"changed":1}')
            report["validation"]["tokens"] = 44
            with self.assertRaises(ValueError):
                verify(model)

    def test_exact_targets_and_stratified_bootstrap(self):
        rows = recorded(audit.sentences())
        self.assertEqual([r["set"] for r in rows], ["p"]*16 + ["t"]*8 + ["k"]*8 + ["control"]*16)
        for row in rows[:16]:
            row["quality"]["vt1"]["utmos"] = 2
        target = audit._panel()[1][0]
        rows[0]["heard"]["vt1"]["ctc"] = target + "s"
        rows[0]["heard"]["vt1"]["whisper"] = target.upper() + " " + target
        rows[-1]["heard"]["vt1"]["ctc"] = ""
        report = audit.summarize(dict(winner="vt1", rows=rows))
        for bound in report["combined"]["paired"]["sm2"]["utmos"]["ci95"]:
            self.assertAlmostEqual(bound, -1 / 3)
        self.assertEqual(report["treated"]["paired"]["sm2"]["utmos"]["ci95"], [-.5, -.5])
        self.assertEqual(report["combined"]["words"], 271)
        self.assertEqual(report["treated"]["targets"], 32)
        self.assertEqual(report["treated"]["values"]["vt1"]["targetMisses"], dict(ctc=1, whisper=0))
        self.assertEqual(report["combined"]["values"]["vt1"]["targetMisses"], dict(ctc=2, whisper=0))
        with self.assertRaises(ValueError):
            audit.summarize(dict(winner="vt2", rows=rows))
        rows[0]["quality"]["teacher"]["utmos"] = float("nan")
        with self.assertRaises(ValueError):
            audit.summarize(dict(winner="vt1", rows=rows))

    def test_decode_and_collect_all_four_label_costs(self):
        cases = audit.choices()
        rows = recorded(deepcopy(cases))
        for case, row in zip(cases, rows, strict=True):
            labels = listening_decode.labels(case)
            self.assertEqual(labels[audit.STOPS.index(case["stop"])], case["text"][:-1].upper().replace(" ", "|"))
            row["audio"] = {n: dict(ms=1, rms=.2, peak=.5, rail=0) for n in audit.NAMES[:-1]}
            sweep.check_row(case, row, "fresh")
        rows[0]["losses"]["sm2"] = [1., 2.]
        with self.assertRaisesRegex(ValueError, "listening scores"):
            sweep.check_row(cases[0], rows[0], "fresh")

    def test_four_choices_keep_fixed_positions_and_separate_assignment_from_choice(self):
        rows = recorded(audit.choices())
        self.assertEqual(len(rows), 24)
        for i in range(0, 24, 4):
            block = rows[i:i+4]
            self.assertEqual([r["stop"] for r in block], list("ptkg"))
            for row in block:
                self.assertEqual(row["alternatives"], [r["text"] for r in block])
        # The first /p/ loses to /g/, but swapping /p/ and /g/ costs more overall.
        rows[0]["losses"]["vt1"] = [2., 3., 3., 1.]
        rows[0]["heard"]["vt1"].update(ctc=rows[3]["target"], whisper=rows[2]["target"])
        rows[4]["heard"]["vt1"]["whisper"] = rows[4]["target"] + " " + rows[7]["target"]
        report = audit.contrasts(rows)
        score = report["combined"]["values"]["vt1"]
        self.assertEqual((score["matched"], score["choices"], score["choiceTies"]), (6, 23, 0))
        self.assertEqual(score["hits"], dict(ctc=23, whisper=23))
        p = report["p"]["values"]["vt1"]
        self.assertEqual(p["confusion"], dict(p=5, g=1))
        self.assertEqual(p["openConfusion"]["whisper"], dict(p=4, k=1, multiple=1))
        self.assertEqual(report["treated"]["sentences"], 18)
        self.assertEqual(report["p"]["paired"]["sm2"]["margin"], dict(median=0, improved=0, regressed=1))

    def test_ties_cannot_win_on_position(self):
        rows = recorded(audit.choices())
        for row in rows[:4]:
            row["losses"]["vt1"] = [1.] * 4
        score = audit.contrasts(rows)["combined"]["values"]["vt1"]
        self.assertEqual((score["matched"], score["ties"]), (5, 1))
        self.assertEqual((score["choices"], score["choiceTies"], score["confusion"]["tie"]), (20, 4, 4))

    def test_reject_missing_reordered_retimed_or_invalid_evidence(self):
        rows = recorded(audit.choices())
        for change in (lambda rs: rs.pop(), lambda rs: rs.reverse(), lambda rs: rs[0].update(index=False),
                       lambda rs: rs[2].update(clock="retimed"), lambda rs: rs[1].update(stop="p"),
                       lambda rs: rs[1]["alternatives"].reverse(), lambda rs: rs[3]["heard"].pop("teacher"),
                       lambda rs: rs[3]["losses"]["vt0"].pop(),
                       lambda rs: rs[4]["losses"].update(vt1=[1., 2., 3., float("inf")])):
            copy = deepcopy(rows)
            change(copy)
            with self.assertRaises(ValueError):
                audit.contrasts(copy)
