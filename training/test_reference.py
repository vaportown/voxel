import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training import reference


class BritishReference(unittest.TestCase):
    def test_only_original_text_enters_one_fixed_pipeline(self):
        rows = json.loads(Path(__file__).with_name("challenge.json").read_text())
        with TemporaryDirectory() as tmp, patch.object(reference, "british") as build:
            work = Path(tmp)
            build.return_value.side_effect = [
                (f"ɜː{i}", struct.pack("<f", i + 1)) for i in range(len(rows))
            ]
            with patch("builtins.print"):
                reference.run(work)
            build.assert_called_once_with(work)
            self.assertEqual([call.args for call in build.return_value.call_args_list],
                             [(row["text"],) for row in rows])
            self.assertEqual(json.loads((work / "reference.json").read_text()),
                             [{"text": row["text"], "phones": f"ɜː{i}"} for i, row in enumerate(rows)])
            for i in range(len(rows)):
                self.assertEqual((work / f"reference-{i}.f32").read_bytes(), struct.pack("<f", i + 1))

    def test_confirm_keeps_validation_and_replaces_only_test_rows(self):
        rows = json.loads(Path(__file__).with_name("challenge.json").read_text())
        tests = json.loads(Path(__file__).with_name("confirm.json").read_text())
        expected = rows[:12] + tests
        with TemporaryDirectory() as tmp, patch.object(reference, "british") as build:
            build.return_value.return_value = ("ɜː", struct.pack("<f", 1))
            with patch("builtins.print"):
                reference.run(Path(tmp), confirm=True)
            build.assert_called_once_with(Path(tmp))
            self.assertEqual([call.args for call in build.return_value.call_args_list],
                             [(row["text"],) for row in expected])
            self.assertEqual(len(expected), 44)
            self.assertTrue({r["text"] for r in rows}.isdisjoint(r["text"] for r in tests))

    def test_exact_utterance_and_no_silent_skips(self):
        token = SimpleNamespace(text="Where", phonemes="wˈɛː")
        chunk = SimpleNamespace(phonemes="wˈɛː?", tokens=[token])
        pipeline = Mock(return_value=[chunk])
        local = Path("voices") / "bf_emma.pt"
        self.assertIs(reference.utterance(pipeline, local, "Where?"), chunk)
        pipeline.assert_called_once_with("Where?", voice=str(local), speed=1.0)
        for output in ([], [chunk, chunk]):
            pipeline.return_value = output
            with self.assertRaises(ValueError):
                reference.utterance(pipeline, "bf_emma.pt", "Where?")
        token.phonemes = ""
        pipeline.return_value = [chunk]
        with self.assertRaisesRegex(ValueError, "skipped"):
            reference.utterance(pipeline, "bf_emma.pt", "Where?")
        chunk.tokens = None
        with self.assertRaisesRegex(ValueError, "skipped"):
            reference.utterance(pipeline, local, "Where?")

    def test_wrong_language_model_fails_before_loading_weights(self):
        with patch.object(reference, "version", return_value="3.8.0"), \
                patch.object(reference.teacher, "asset") as asset, patch.dict(reference.os.environ):
            with self.assertRaisesRegex(RuntimeError, "3.7.1"):
                reference.british(Path("."))
            asset.assert_not_called()
