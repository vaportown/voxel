from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import flow_select as select, phase, phone_select, shape, tournament as t
from .test_word_select import entry


NAMES = ["m4", "sm2", "fs0", "fs1", "fs2", "fs3", "tr0", "tr1", "tr2", "tr3",
         "lp0", "lp1", "lp2", "ft0", "ft1", "ft2"]


class ExcitationSelection(unittest.TestCase):
    def test_quality_or_edits_without_recognizer_regression(self):
        entries = [entry(n) for n in NAMES]
        entries[2] = entry("fs0", 0, 11, 5.)
        entries[3] = entry("fs1", 21, 0, 5.)
        entries[4] = entry("fs2", 0, 0, 2.96999)
        entries[5] = entry("fs3", utmos=3.02999)
        self.assertFalse(select.decision(entries)[1])
        entries[6] = entry("tr0", 19, 10, 2.97)
        self.assertEqual(select.decision(entries), ("tr0", True))
        entries[7] = entry("tr1", utmos=3.03)
        self.assertEqual(select.decision(entries), ("tr1", True))

    def test_fallback_excludes_controls_and_rejects_bad_entries(self):
        entries = [entry(n) for n in NAMES]
        entries[0] = entry("m4", 0, 0, 5.)
        entries[-1] = entry("ft2", utmos=3.02)
        self.assertEqual(select.decision(entries), ("ft2", False))
        for bad in (entries[:-1], entries[::-1], entries[:-1] + [dict(entries[-1], raw=0)],
                    entries[:-1] + [dict(entries[-1], utmos=float("nan"))]):
            with self.assertRaises(ValueError):
                select.decision(bad)

    def test_mean_control_cannot_win_or_become_the_diagnostic(self):
        names = ["m4", "sm2", *(f"cy{i}" for i in range(12))]
        entries = [entry(n) for n in names]
        entries[-2] = entry("cy10", 0, 0, 5.)
        entries[-1] = entry("cy11", utmos=3.01)
        self.assertEqual(select.decision(entries, "cycle"), ("cy11", False))
        entries[3] = entry("cy1", 20, 9)
        self.assertEqual(select.decision(entries, "cycle"), ("cy1", True))
        with self.assertRaisesRegex(ValueError, "controls"):
            select.decision(entries[:-1], "cycle")

    def test_spectral_and_phase_candidates_share_the_same_baseline(self):
        names = ["m4", "sm2", *select.GRIDS["dispersion"]]
        configs, cases = shape.development_cases("dispersion")
        self.assertEqual(cases[0]["names"], names)
        self.assertEqual(names[2:], list(configs))
        entries = [entry(n) for n in names]
        self.assertFalse(select.decision(entries, "dispersion")[1])
        for candidate in ("pa1", "pd0"):
            trial = entries.copy()
            trial[names.index(candidate)] = entry(candidate, 19, 10)
            self.assertEqual(select.decision(trial, "dispersion"), (candidate, True))

    def test_recompute_and_verify_without_teacher_inputs(self):
        configs, cases = shape.development_cases("flow")
        self.assertEqual(cases[0]["names"], NAMES)
        rows = []
        for case in cases:
            row = {k: v for k, v in case.items() if k != "names"}
            row.update(audio={n: dict(ms=1., rms=.1, rail=0, peak=.4) for n in NAMES},
                       heard={n: dict(ctc="", whisper="") for n in NAMES},
                       quality={n: dict(utmos=3.) for n in NAMES})
            rows.append(row)
        rows[0]["heard"]["tr0"]["whisper"] = rows[0]["text"].lower().split()[0]
        candidates = shape.ranking(rows, NAMES)
        words = candidates[0]["words"]
        scores = {n: {e: dict(word_edits=words - int(n == "tr0" and e == "whisper"))
                      for e in t.bench.ENGINES} for n in NAMES}
        pins = dict(dynamic="test")
        data = dict(run=select.RUN, parents=phase.PARENTS, configs=configs, models=pins,
                    rows=rows, candidates=candidates, scores=scores)
        with TemporaryDirectory() as tmp, patch.object(t, "HERE", Path(tmp)), \
                patch.object(shape, "development_cases", return_value=(configs, cases)), \
                patch.object(phone_select, "BROAD", sha256(b"broad").hexdigest()):
            work = Path(tmp)
            out = work / "out"
            out.mkdir()
            (out / "broad-net.json").write_bytes(b"broad")
            t.bench.save(work / "shape-shortlist.json", dict(sha256=pins))
            t.bench.save(out / "flow.json", data)
            choice = select.select(out)
            self.assertIs(choice["qualified"], True)
            self.assertNotIn("vowelMap", choice)
            t.bench.save(work / "flow-choice.json", choice)
            self.assertEqual(select.verify(work, pins), ("tr0", "sm2"))
            self.assertEqual(t.load(out, "locked"), choice)
            for bad in (dict(winner="tr1"), dict(run="other"), dict(qualified=1), dict(settings={})):
                t.bench.save(work / "flow-choice.json", dict(choice, **bad))
                with self.assertRaises(ValueError):
                    select.verify(work, pins)
            t.bench.save(work / "flow-choice.json", choice)
            (out / "broad-net.json").write_bytes(b"other")
            with self.assertRaises(ValueError):
                select.verify(work, pins)
            scores["tr0"]["whisper"]["word_edits"] = words
            t.bench.save(out / "flow.json", data)
            with self.assertRaisesRegex(ValueError, "recognizer"):
                select.select(out)
