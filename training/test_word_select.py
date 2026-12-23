from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import phase, phone_select, shape, tournament as t, word_select as select


NAMES = ["m4", "rp2", "sm2", "wb0", "wb1", "wb2", "wb3", "vv0", "vv1", "vv2", "vv3", "wv0", "wv1"]


def entry(name, ctc=20, whisper=10, utmos=3.):
    raw = ctc + whisper
    return dict(id=name, words=308, bounded=raw, raw=raw, characters=raw, utmos=utmos,
                edits=dict(ctc=ctc, whisper=whisper))


class Selection(unittest.TestCase):
    def test_filters_before_ranking_and_accepts_quality_at_the_limit(self):
        entries = [entry(name) for name in NAMES]
        entries[3] = entry("wb0", 0, 11, 5.)
        entries[4] = entry("wb1", 21, 0, 5.)
        entries[5] = entry("wb2", 0, 0, 2.96999)
        entries[6] = entry("wb3", 20, 10, 5.)
        entries[7] = entry("vv0", 19, 10, 2.97)
        self.assertEqual(select.decision(entries), ("vv0", True))
        entries[-1] = entry("wv1", 20, 9, 3.2)
        self.assertEqual(select.decision(entries), ("wv1", True))

    def test_fallback_excludes_controls_and_rejects_incomplete_or_inconsistent_data(self):
        entries = [entry(name) for name in NAMES]
        entries[0] = entry("m4", 0, 0, 5.)
        entries[-1] = entry("wv1", utmos=4.)
        self.assertEqual(select.decision(entries), ("wv1", False))
        for invalid in (entries[:-1], entries[::-1], entries[:-1] + [entries[-2]],
                        entries[:-1] + [dict(entries[-1], raw=1)]):
            with self.assertRaises(ValueError):
                select.decision(invalid)

    def test_recompute_counts_and_lock_only_the_selected_diagnostic(self):
        configs = {name: dict(i=i) for i, name in enumerate(NAMES[3:])}
        cases = sorted(shape.prompts(NAMES) + shape.prompts(NAMES, 1), key=lambda r: r["index"])
        rows = [dict(r, heard={n: dict(ctc="", whisper="") for n in NAMES},
                     quality={n: dict(utmos=3.) for n in NAMES}) for r in cases]
        rows[0]["heard"]["wb2"]["ctc"] = rows[0]["text"].split()[0].lower()
        candidates = shape.ranking(rows, NAMES)
        scores = {n: {e: dict(word_edits=308 - int(n == "wb2" and e == "ctc"))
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
            (work / "word-vowels.json").write_bytes(b"vowels")
            t.bench.save(work / "shape-shortlist.json", dict(sha256=pins))
            t.bench.save(out / "diction.json", data)
            choice = select.select(out)
            self.assertIs(choice["qualified"], True)
            self.assertEqual(choice["development"][5]["edits"], dict(ctc=307, whisper=308))
            t.bench.save(work / "word-choice.json", choice)
            self.assertEqual(select.verify(work, pins), ("wb2", "sm2"))
            self.assertEqual(t.load(out, "locked"), choice)
            for change in (dict(qualified=False), dict(qualified=1), dict(winner="wb3"),
                           dict(vowelMap="other"), dict(comparison="rp2"), dict(settings={})):
                t.bench.save(work / "word-choice.json", dict(choice, **change))
                with self.assertRaises(ValueError):
                    select.verify(work, pins)
            t.bench.save(work / "word-choice.json", choice)
            (out / "broad-net.json").write_bytes(b"other")
            with self.assertRaises(ValueError):
                select.verify(work, pins)
            scores["wb2"]["ctc"]["word_edits"] = 306
            t.bench.save(out / "diction.json", data)
            with self.assertRaisesRegex(ValueError, "recognizer"):
                select.select(out)
