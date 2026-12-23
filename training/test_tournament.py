from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import tournament as t


class Tournament(unittest.TestCase):
    def test_reproducible_selection_includes_each_mechanism_and_exploration(self):
        metrics = {name: {"ctc": dict(word_edits=i, character_edits=2*i)}
                   for i, name in enumerate(t.TRIALS)}
        keep = t.shortlist(metrics)
        self.assertEqual(keep, t.shortlist(metrics))
        self.assertEqual(len(set(keep)), 6)
        self.assertEqual(keep[:5], [t.SHIFTS[0], t.LOW[0], t.WEIGHTS[0], *t.SHIFTS[1:3]])
        self.assertNotIn(keep[5], keep[:5])

    def test_match_whole_target_and_compare_same_sentence(self):
        rows = [dict(text="I like camp.", target="camp",
                     heard={"base": dict(ctc="i like camping"), "early10": dict(ctc="i like camp")})]
        scores = t.summarize(rows)
        self.assertEqual(scores["base"]["ctc"]["hits"], 0)
        self.assertEqual(scores["early10"]["ctc"]["hits"], 1)
        self.assertEqual(scores["early10"]["ctc"]["paired"]["word_edits_delta"], -1)

    def test_changed_sentinel_transcript_aborts_scoring(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(t, "parallel"):
            root = Path(tmp)
            rows = [dict(names=["base"], cached={"ctc": "camp"})]
            t.bench.save(root / "demo-0-heard.json", {0: dict(heard={"base": {"ctc": "cap"}})})
            with self.assertRaisesRegex(ValueError, "sentinel"):
                t.run(root, "demo", rows)

    def test_finalists_locked_before_any_fresh_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t.bench.save(root / "results.json", dict(finalists=["early10", "w01"]))
            def simulate(work, phase, rows):
                if phase == "fresh":
                    self.assertEqual(t.load(work, "locked")["winner"], "w01")
                    self.assertEqual(len(rows), 48)
                    self.assertEqual(rows[0]["names"], ["base", "w01", "shipping", "teacher"])
                for row in rows:
                    row["heard"] = {n: dict(ctc="camp" if n == "w01" else "cap") for n in row["names"]}
                return rows
            with patch.object(t, "previous", return_value={"benchmark": [dict(text="Camp.")]}), \
                    patch.object(t, "run", side_effect=simulate):
                self.assertEqual(t.validate(root, root)["winner"], "w01")


class MatchedComparisons(unittest.TestCase):
    def test_repeated_targets_and_spelling_variants(self):
        from .rescore import compare
        rows = [dict(text=line, target="camp", heard={"base": dict(ctc="grey camp"),
                                                     "w01": dict(ctc="gray camp")})
                for line in ("Gray camp.", "A gray camp.")]
        result = compare(rows, "w01", "base", "ctc")
        self.assertEqual(result["raw"], {"base": 3, "w01": 1})
        self.assertEqual(result["spelling"], {"base": 1, "w01": 1})
        self.assertEqual(result["groups"], 1)
        self.assertEqual(result["improved"], 2)
        self.assertEqual(result["pairedGroups"]["wer_delta_ci95"], [-0.4, -0.4])
        for row in rows:
            del row["target"]
        self.assertEqual(compare(rows * 4, "w01", "base", "ctc")["groups"], 2)

    def test_missing_lyrics_cannot_silently_change_the_comparison(self):
        from .rescore import audit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t.bench.save(root / "diagnose.json", dict(commit="a", previous=1, rows=[]))
            with self.assertRaisesRegex(ValueError, "Missing or reordered"):
                audit(root)
            self.assertFalse((root / "paired.json").exists())

    def test_default_voice_has_its_own_independent_baseline(self):
        rows = [dict(text="A camp.", target="camp",
                     heard={"classic": {"ctc": "a camp", "whisper": "a cap"}})]
        scores = t.summarize(rows, baseline="classic")["classic"]
        self.assertEqual(scores["ctc"]["hits"], 1)
        self.assertEqual(scores["whisper"]["word_edits"], 1)
        self.assertNotIn("paired", scores["whisper"])
