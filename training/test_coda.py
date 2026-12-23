from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from training import coda


class CodaTest(unittest.TestCase):
    def test_disjoint_targets_and_positions(self):
        rows = coda.examples()
        for split in ("fit", "probe"):
            part = [r for r in rows if r["split"] == split]
            self.assertEqual(len(part), 24)
            self.assertEqual(len({r["target"] for r in part}), 12)
            self.assertEqual(sum(r["text"][:-1].endswith(" " + r["target"]) for r in part), 12)
        self.assertEqual(sum(r["target"] == "stop" and r["split"] == "probe" for r in rows), 3)

    def test_choose_without_reusing_test_words(self):
        rows = [dict(context=k, text="We like soup.", target="soup",
                     files=[k + str(i) for i in range(len(coda.GRID))])
                for k in coda.CONTEXTS for _ in range(12)]
        decoder = Mock()

        def score(file, targets):
            self.assertEqual(targets, ["we|like|soup"])
            if file.name == "final2":
                return "we like soup", [10.]
            if file.name.startswith("linked"):
                return "we like soup", [0.]
            return "we like soap", [0.]

        decoder.compare.side_effect = score
        result, _ = coda.fit(Path("."), rows, decoder)
        self.assertEqual(result, dict(final=coda.GRID[2], linked=(0, 0)))
        decoder.compare.side_effect = lambda *_: ("", [float("inf")])
        with self.assertRaises(ValueError):
            coda.fit(Path("."), rows, decoder)

    def test_reuse_only_identical_renders_and_count_paired_changes(self):
        rows = [dict(text="We like soup.", target="soup", files=["a", "a"]),
                dict(text="Please stop.", target="stop", files=["b", "c"])]
        decoder = Mock(side_effect=["we like soup", "please start", "please stop"])
        calls = coda.evaluate(Path("."), rows, "whisper", decoder)
        self.assertEqual(calls, 3)
        with patch.object(coda.bench, "RESAMPLES", 100):
            score = coda.summarize(rows, "whisper")
        self.assertEqual(score["source"]["target_hits"], 1)
        self.assertEqual(score["fitted"]["target_hits"], 2)
        self.assertEqual(score["paired"]["word_edits_delta"], -1)
        self.assertEqual(score["paired"]["tied"], 1)

    def test_reject_missing_or_reordered_renders(self):
        with patch.object(coda, "command"), patch.object(coda.bench, "save"), \
             patch.object(Path, "read_text", return_value="[]"), \
             patch.object(coda, "examples", return_value=[]):
            with self.assertRaises(ValueError):
                coda.render(Path("."), "probe", [])
