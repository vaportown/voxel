import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import quality96 as quality

bench = quality.bench


class Quality96Test(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.texts = quality.validation()
        bench.save(self.work / "validation.json", self.texts)
        # Almost all fake transcripts are exact. Skip their distance matrices.
        distance = bench.recognize.distance
        fast = patch.object(bench.recognize, "distance", lambda a, b: 0 if a == b else distance(a, b))
        fast.start()
        self.addCleanup(fast.stop)

    def write_workers(self, errors):
        for part in range(bench.PARTS):
            rows = []
            for i in range(part, len(self.texts), bench.PARTS):
                text = self.texts[i][:-1].lower()
                row = dict(index=i)
                for engine in bench.ENGINES:
                    row[engine] = {name: text + errors.get((i, engine, name), "")
                                   for name in quality.SETTINGS}
                rows.append(row)
            bench.save(self.work / f"validation-{part}.json", rows)

    def test_rank_uses_both_decoders_then_characters_then_order(self):
        self.write_workers({})
        self.assertEqual(quality.select(self.work)["winner"], "pulse")
        self.write_workers({(0, "ctc", "pulse"): " extra", (3, "whisper", "projection"): " xyz",
                            (2, "whisper", "hybrid"): " z", (7, "ctc", "blend"): " x",
                            (4, "ctc", "projection"): " z"})
        result = quality.select(self.work)
        self.assertEqual(result["winner"], "hybrid")
        for engine in result["metrics"].values():
            self.assertEqual(engine["contacts"]["exact"], 44)
        bench.save(self.work / "validation-1.json", [])
        with self.assertRaisesRegex(ValueError, "worker"):
            quality.select(self.work)
        bench.save(self.work / "validation.json", self.texts[::-1])
        with self.assertRaisesRegex(ValueError, "order"):
            quality.select(self.work)

    def test_missing_transcripts_stop_before_asset_downloads(self):
        self.write_workers({})
        bench.save(self.work / "selection.json", quality.select(self.work))
        worker = self.work / "validation-2.json"
        rows = quality.read(worker)
        del rows[0]["whisper"]["pulse"]
        bench.save(worker, rows)
        with patch.object(quality, "prefetch") as fetch:
            with self.assertRaisesRegex(ValueError, "transcripts"):
                quality.test_winner(self.work)
            worker.unlink()
            with self.assertRaises(FileNotFoundError):
                quality.test_winner(self.work)
            fetch.assert_not_called()

    def test_one_winner_with_consistent_labels_and_paired_direction(self):
        self.write_workers({})
        winner = quality.select(self.work)
        bench.save(self.work / "selection.json", winner)
        rows = bench.corpus()
        bench.save(self.work / "render96.json", [r["text"] for r in rows])
        for i in (0, 1):
            refs = [dict(r, phones="a") for r in rows[i * 48:(i + 1) * 48]]
            bench.save(self.work / f"reference96-{i}.json", refs)
        for row in rows:
            for engine in bench.ENGINES:
                row[engine] = dict.fromkeys(bench.VOICES, row["text"][:-1].lower())
        rows[0]["ctc"]["baseline"] = ""
        rows[1]["whisper"]["contacts"] = ""
        for i in range(bench.PARTS):
            bench.save(self.work / f"benchmark96-{i}.json", rows[i::bench.PARTS])
        with patch.object(bench, "RESAMPLES", 80), patch("builtins.print"), \
                patch.object(bench.recognize, "assets") as ctc, \
                patch.object(bench.whisper_check, "assets") as whisper, \
                patch.object(quality.teacher, "asset"), patch.object(quality, "command") as run:
            quality.test_winner(self.work)
        ctc.assert_called_once_with(self.work / "recognizer")
        whisper.assert_called_once_with(self.work / "whisper")
        self.assertCountEqual([c.args for c in run.call_args_list if c.args[0] == "node"],
                              [("node", "quality96.mjs", self.work, str(i), "pulse")
                               for i in range(4)])
        report = quality.read(self.work / "quality96.json")
        self.assertEqual(report["combined"]["ctc"]["paired"]["better"], 1)
        self.assertEqual(report["combined"]["whisper"]["paired"]["worse"], 1)
        self.assertEqual(report["rows"][0]["ctc"]["mismatches"], {"contacts": ""})
        self.assertEqual(report["rows"][1]["whisper"]["mismatches"], {"pulse": ""})
        previous = copy.deepcopy(report)
        with patch("builtins.print"):
            quality.verify(report, previous)
        previous["rows"][3]["whisper"]["mismatches"]["contacts"] = ""
        with self.assertRaisesRegex(ValueError, "Control"):
            quality.verify(report, previous)
        bench.save(self.work / "selection.json", dict(winner, winner="blend"))
        with self.assertRaisesRegex(ValueError, "selection"):
            quality.test_winner(self.work)
