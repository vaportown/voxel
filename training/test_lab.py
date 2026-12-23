from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import lab, lab_fit, lab_source


class Lab(unittest.TestCase):
    def test_search_budget_and_seeded_exploration(self):
        chosen = draws = 0
        for key, grid in (("net", lab_fit.variants()), ("air", lab_source.settings())):
            for i, c in enumerate(grid.values()):
                c["loss"] = i / 100.
            keep, explore = lab.choose(grid, key)
            self.assertEqual((keep, explore), lab.choose(grid, key))
            self.assertEqual(len(set(keep + explore)), 8)
            self.assertEqual({grid[n]["family"] for n in keep}, set(lab.FAMILIES[key]))
            chosen += len(keep + explore)
            draws += len(explore)
            grid[keep[0]]["loss"] = float("nan")
            with self.assertRaises(ValueError):
                lab.choose(grid, key)
        self.assertEqual((chosen, draws), (16, 3))

    def test_decoder_repetition_is_counted_but_bounded_for_selection(self):
        rows = [dict(text="A red car.", target="red",
                     heard={"a": {"ctc": "a red car", "whisper": "x " * 30}})]
        self.assertEqual(lab.cost(rows, "a")[:3], (3, 1, 30))

    def test_previous_challenger_must_match_before_selection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "prior").mkdir()
            (path / "prior/w12.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "previous challenger"):
                lab.finish(path, path)
            self.assertFalse((path / "locked.json").exists())

    def test_ledger_distinguishes_reused_ids_and_detects_conflicts(self):
        from .lab_ledger import combine
        first = dict(id="w12", run=1, loss=123)
        second = dict(id="w12", run=2, loss=321)
        self.assertEqual(combine([second], [first, first]), [first, second])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            combine([first], [dict(first, loss=0)])

    def test_committed_history_keeps_distinct_observations(self):
        from .lab_ledger import combine, read
        history = read(Path(__file__).with_name("experiments.jsonl"))
        self.assertEqual(history, combine(history))
        first = [r for r in history if r["run"] == 51245570221]
        second = [r for r in history if r["run"] == 51249788740]
        self.assertEqual((len(first), len(second)), (24, 120))
        self.assertEqual(sum("development" in r for r in second), 16)
        self.assertEqual(sum("regression" in r for r in second), 4)
        self.assertEqual([r["id"] for r in second if "fresh" in r], ["d2"])
