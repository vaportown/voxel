from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from training.pairs import evaluate


class PairScores(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "pairs.json"
        data = {"settings": ["speech-dry", "speech-speech", "singing-dry-60",
                             "singing-speech-60", "singing-sung-60", "singing-dry-67",
                             "singing-speech-67", "singing-sung-67"],
                "pairs": [[c + "in", c + "en"] for c in "abcdefghjklm"]}
        self.manifest.write_text(json.dumps(data))
        for i in range(192):
            (self.root / f"choice-{i}.f32").write_bytes(bytes(400))

    def test_preference_for_one_word_never_counts_as_both(self):
        def fixed(path, pair):
            return pair[1], (2, 3)
        results = evaluate(self.root, fixed)
        self.assertEqual(len(results), 8)
        for group in results.values():
            self.assertEqual((group["correct"], group["both"], group["exact"]), (12, 0, 12))
            self.assertEqual(group["matched"], 0)
            self.assertEqual([r["margin"] for r in group["rows"]], [1, -1]*12)

    def test_match_cancels_a_constant_label_preference(self):
        def biased(path, pair):
            second = int(path.stem.split("-")[1]) % 2
            return "", (0, 9 if second else 12)
        for group in evaluate(self.root, biased).values():
            self.assertEqual(group["correct"], 12)
            self.assertEqual(group["both"], 0)
            self.assertEqual(group["matched"], 12)

    def test_ties_and_incomplete_data(self):
        tie = lambda path, pair: ("", (1, 1))
        self.assertEqual(evaluate(self.root, tie)["speech-speech"]["correct"], 0)
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate(self.root, lambda path, pair: ("", (0, float("nan"))))
        (self.root / "choice-5.f32").unlink()
        with self.assertRaisesRegex(ValueError, "take"):
            evaluate(self.root, tie)
        data = json.loads(self.manifest.read_text())
        data["pairs"][0] = data["pairs"][1][::-1]
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "distinct"):
            evaluate(self.root, tie)
