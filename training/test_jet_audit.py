from copy import deepcopy
import unittest

from . import jet_audit, shape_check, sweep


class Sibilants(unittest.TestCase):
    def test_every_worker_keeps_all_six_recordings_of_a_contrast(self):
        cases = shape_check.confirm_cases("jt6", flow="jetpairs")
        self.assertEqual(len({r["text"] for r in cases}), 48)
        for parts in (2, 3):
            groups = [sweep.positions("jetpairs", 48, i, parts) for i in range(parts)]
            self.assertEqual(sorted(sum(groups, [])), list(range(48)))
            for group in groups:
                for i in group:
                    self.assertEqual(cases[i]["names"], shape_check.JET_NAMES)
                    for j in range(6):
                        k = 6 * (i // 6) + j
                        self.assertIn(k, group)
                        self.assertIn(cases[k]["target"], [cases[i]["target"], cases[i ^ 1]["target"]])
        with self.assertRaises(ValueError):
            sweep.positions("jetpairs", 46, 0, 2)

    def test_measure_directions_in_matched_contexts(self):
        names = ["jt6", "sm2", "teacher"]
        rows = jet_audit.cases(names)
        for row in rows:
            row.pop("names")
            row["losses"] = {n: [2., 5.] for n in names}
            row["heard"] = {n: dict(ctc=row["target"], whisper="") for n in names}
            if row["context"] == "write" and row["voicing"] == "voiced":
                row["losses"]["jt6"] = [5., 2.]
        audit = jet_audit.summarize(rows, names)
        self.assertEqual(audit["combined"]["lexicalPairs"], 8)
        self.assertEqual(audit["combined"]["values"]["jt6"]["choices"], 40)
        self.assertEqual(audit["write"]["values"]["jt6"]["voiced"]["choices"], 0)
        self.assertEqual(audit["write"]["values"]["jt6"]["unvoiced"]["choices"], 8)
        self.assertEqual(audit["type"]["values"]["jt6"]["both"], 8)
        self.assertEqual(audit["type"]["values"]["jt6"]["hits"], {"ctc": 16, "whisper": 0})
        bad = deepcopy(rows)
        bad[0]["context"] = "type"
        for data in (rows[:-1], rows[::-1], bad):
            with self.assertRaises(ValueError):
                jet_audit.summarize(data, names)
