import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import benchmark96 as bench


class Benchmark96Test(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.rows = bench.corpus()
        self.texts = [row["text"] for row in self.rows]
        self.assertEqual(len(set(self.texts)), 96)
        self.assertEqual([sum(len(s.split()) for s in self.texts[i:i + 32])
                          for i in (0, 32, 64)], [235, 214, 209])
        bench.save(self.work / "render96.json", self.texts)

    def test_distributed_references_preserve_global_indices(self):
        with patch.object(bench.reference, "british") as british:
            british.return_value.side_effect = lambda text: ("ə", text.encode())
            for part in (1, 0):
                bench.generate(self.work, part)
        halves = [json.loads((self.work / f"reference96-{i}.json").read_text()) for i in (0, 1)]
        self.assertEqual([r["text"] for r in halves[0]+halves[1]], self.texts)
        for i, text in enumerate(self.texts):
            self.assertEqual((self.work / f"reference-{i}.f32").read_text(), text)

    def test_all_takes_are_decoded_once_by_each_engine_without_prompts(self):
        pcm = struct.pack("<f", 0.1) * 100
        with patch.object(bench.reference, "british") as british:
            british.return_value.return_value = ("tɛst", pcm)
            bench.generate(self.work)
            british.assert_called_once_with(self.work)
            self.assertEqual([c.args for c in british.return_value.call_args_list],
                             [(text,) for text in self.texts])

        predictions = {}
        for i, text in enumerate(self.texts):
            ref = text[:-1]
            predictions[self.work / f"reference-{i}.f32"] = "  " + ref.upper() + " "
            for name in ("baseline", "contacts"):
                path = self.work / f"take-{i}-{name}.f32"
                path.write_bytes(pcm)
                # One Classic deletion and one empty contacts transcript.
                if i == 0 and name == "baseline":
                    predictions[path] = ref.split(" ", 1)[1]
                elif i == 32 and name == "contacts":
                    predictions[path] = ""
                else:
                    predictions[path] = ref

        with patch.object(bench.recognize, "recognizer") as ctc, \
                patch.object(bench.whisper_check, "recognizer") as whisper, patch("builtins.print"):
            for decoder in (ctc, whisper):
                decoder.return_value.side_effect = predictions.__getitem__
            for part in range(4):
                bench.score(self.work, part)
            for decoder in (ctc, whisper):
                self.assertEqual(decoder.call_count, 4)
                self.assertCountEqual([c.args for c in decoder.return_value.call_args_list],
                                      [(p,) for p in predictions])
            with patch.object(bench, "RESAMPLES", 80):
                result = bench.report(self.work)

        self.assertEqual(result, json.loads((self.work / "benchmark96.json").read_text()))
        self.assertEqual([r["text"] for r in result["rows"]], self.texts)
        self.assertEqual(result["rows"][32]["ctc"]["mismatches"], {"contacts": ""})
        self.assertEqual(result["rows"][0]["ctc"]["outcome"], "better")
        self.assertEqual(result["rows"][32]["ctc"]["outcome"], "worse")
        for engine in bench.ENGINES:
            total = result["combined"][engine]
            self.assertEqual(total["kokoro"]["exact"], 96)
            self.assertEqual(total["baseline"]["wer"], 1 / 658)
            lost = len(self.texts[32].split())
            self.assertEqual(total["contacts"]["word_edits"], lost)
            paired = total["paired"]
            self.assertEqual([paired[k] for k in ("better", "tied", "worse")], [1, 94, 1])
            self.assertEqual(paired["wer_delta"], (lost - 1) / 658)
            self.assertEqual(result["challenge"][engine]["baseline"]["word_edits"], 1)
            self.assertEqual(result["confirm"][engine]["contacts"]["word_edits"], lost)
            self.assertEqual(result["generalization"][engine]["paired"]["wer_delta_ci95"], [0, 0])

    def test_report_rejects_missing_partial_or_misaligned_results(self):
        refs = [{**r, "phones": "tɛst"} for r in self.rows]
        ref_path = self.work / "reference96.json"
        bench.save(ref_path, refs[::-1])
        with self.assertRaisesRegex(ValueError, "Kokoro"):
            bench.report(self.work)
        bench.save(ref_path, refs)
        bench.save(self.work / "render96.json", self.texts[::-1])
        with self.assertRaisesRegex(ValueError, "Voxel"):
            bench.report(self.work)
        bench.save(self.work / "render96.json", self.texts)
        with self.assertRaisesRegex(ValueError, "Missing worker"):
            bench.report(self.work)
        path = self.work / "benchmark96-0.json"
        rows = self.rows[::4]
        for message, invalid in (("Incomplete", rows[:-1]), ("order", rows[::-1]),
                                 ("transcripts", rows)):
            bench.save(path, invalid)
            with self.assertRaisesRegex(ValueError, message):
                bench.report(self.work)
        self.assertFalse((self.work / "benchmark96.json").exists())

    def test_paired_resampling_retains_the_sentence_denominator(self):
        with patch.object(bench, "RESAMPLES", 80):
            paired = bench.paired([5, 10, 5], [-1, -2, -1])
        self.assertEqual(paired["wer_delta_ci95"], [-0.2, -0.2])
        self.assertEqual(paired["better"], 3)
