"""Exercise scheduler and renderer handoff without a model or audio."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.search import BASE, RANGES, candidates, evaluate, regularize, search, settings


class SearchTest(unittest.TestCase):
    def test_candidates_are_deterministic_distinct_and_bounded(self):
        options = candidates()
        self.assertEqual(options, candidates())
        self.assertEqual(options[0], settings(BASE))
        self.assertGreaterEqual(len(options), 101)
        self.assertEqual(len({json.dumps(x, sort_keys=True) for x in options}), len(options))
        for x in options:
            values = {**x["speech"], **x["voice"]}
            self.assertEqual(set(values), set(RANGES))
            for key, (lo, hi, _) in RANGES.items():
                self.assertTrue(lo <= values[key] <= hi)

    def test_validation_selects_independently_and_test_data_stays_unused(self):
        rows = [{"split": "train", "text": f"Phrase {i}" + ".?"[i % 2]} for i in range(64)]
        rows.insert(1, {"split": "test"})  # even reading the text would fail
        rounds = []
        options = candidates()

        def batch(subset, texts):
            self.assertEqual(subset[0], options[0])
            self.assertTrue(all(t.startswith("Phrase ") for t in texts))
            rounds.append(set(texts))
            # First candidate wins every fit round. The second wins validation.
            order = [2, 1] if len(rounds) == 4 else [1, 2]
            ranks = {i: rank for rank, i in enumerate(order)}
            return [(ranks.get(options.index(setting), 3), 1, 0.1)
                    for setting in subset for _ in texts]

        winner, metrics = search(rows, batch)
        self.assertEqual([len(x) for x in rounds], [2, 4, 6, 16])
        self.assertEqual(len(set.union(*rounds)), 28)
        self.assertEqual(metrics["renders"], 358)
        self.assertEqual(metrics["selected"], 2)
        self.assertEqual(winner, options[2])
        self.assertEqual({x["index"] for x in metrics["validation"]}, {0, 1, 2})
        self.assertEqual(regularize((1, 1, 0.1), (2, 1, 0.1), BASE["pitch"]), 0)
        self.assertGreater(regularize((1, 1, 0.1), (1, 1.5, 0.2), BASE["pitch"]), 0)

    @patch("training.search.subprocess.run")
    def test_audio_paths_match_their_ctc_targets_and_clean_up(self, render):
        render.return_value.stdout = json.dumps([[1, 0.1], [2, 0.2]] * 2)
        pairs = []

        class Frozen:
            def loss(self, path, target):
                pairs.append((path.name, target))
                return 0.5

        with tempfile.TemporaryDirectory() as work:
            rows = evaluate(work, Frozen(), candidates()[:2], ["I'm here.", "Is it?"])
            self.assertEqual(len(rows), 4)
            self.assertEqual(pairs, [("0.f32", "i'm here"), ("1.f32", "is it"),
                                     ("2.f32", "i'm here"), ("3.f32", "is it")])
            self.assertEqual(list(Path(work).iterdir()), [])
