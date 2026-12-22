import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.evaluate import CONDITIONS, CONTEXT, run, score


class BenchmarkTest(unittest.TestCase):
    def test_only_audio_identifiers_reach_the_decoder(self):
        inputs = [("She sang.", "first.f32"), ("Was it you?", "second.f32")]
        calls = []

        def recognize(file):
            calls.append(file)
            return {"first.f32": " SHE   sang ", "second.f32": "was it me"}[file]

        self.assertEqual(score(recognize, inputs), {
            "words": 5, "word_edits": 1, "characters": 18, "character_edits": 3,
            "sentences": 2, "exact": 1,
        })
        self.assertEqual(calls, ["first.f32", "second.f32"])

    def test_context_shares_one_decoder_and_keeps_the_old_result_format(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            expected = {}
            for group in ("unseen", "novel"):
                rows = json.loads(Path(__file__).with_name(group + ".json").read_text())
                for i, row in enumerate(rows):
                    name = f"{group}-{i}.f32"
                    (work / name).touch()
                    expected[name] = row["text"][:-1]
                    row["files"] = dict.fromkeys(CONTEXT, name)
                (work / f"{group}-bench.json").write_text(json.dumps(rows))
                if group == "unseen":
                    for i, row in enumerate(rows):
                        row["files"] = dict.fromkeys(CONDITIONS, f"unseen-{i}.f32")
                    (work / "bench.json").write_text(json.dumps(rows))

            with patch("training.evaluate.recognizer") as load, patch("builtins.print"):
                load.return_value.side_effect = lambda path: expected[path.name]
                run(work, "ctc", context=True)
                load.assert_called_once_with(work)
                self.assertEqual(load.return_value.call_count, 2 * 16 * len(CONTEXT))
                metrics = json.loads((work / "ctc.json").read_text())
                self.assertEqual(set(metrics), {"unseen", "novel"})
                for group in metrics.values():
                    self.assertEqual(set(group), set(CONTEXT))
                    self.assertTrue(all(item["exact"] == 16 for item in group.values()))
                run(work, "ctc")
                self.assertEqual(set(json.loads((work / "ctc.json").read_text())), set(CONDITIONS))

                (work / "novel-bench.json").write_text(json.dumps(rows[::-1]))
                with self.assertRaisesRegex(ValueError, "corpus order"):
                    run(work, "ctc", context=True)
                self.assertEqual(load.call_count, 2)
