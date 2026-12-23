import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.song_score import manifests


class SongManifestTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        corpus = json.loads(Path(__file__).with_name("novel.json").read_text())
        self.expected = {}
        for group in ("low-short", "low-long", "high-short", "high-long"):
            samples = {"speech": [], "sung": []}
            rows = []
            for i, row in enumerate(corpus):
                files = {}
                for model, takes in samples.items():
                    path = self.work / f"{group}-{i}-{model}.f32"
                    path.write_bytes(bytes(4))
                    takes.append((row["text"], path))
                    files[model] = path.name
                rows.append({"text": row["text"], "files": files})
            (self.work / f"{group}.json").write_text(json.dumps(rows))
            self.expected[group] = samples

    def test_every_condition_keeps_the_corpus_order(self):
        self.assertEqual(manifests(self.work), self.expected)

    def test_rejects_incomplete_reordered_or_reused_takes(self):
        path = self.work / "high-long.json"
        rows = json.loads(path.read_text())
        for invalid in (rows[:-1], rows[::-1], [rows[0], *rows[:-1]]):
            path.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "corpus order"):
                manifests(self.work)

        files = rows[0]["files"]
        for message, invalid in (
            ("both speech and sung", {"speech": files["speech"]}),
            ("distinct filename", {**files, "sung": "low-short-0-sung.f32"}),
            ("local PCM basename", {**files, "sung": "../outside.f32"}),
            ("benchmark directory", {**files, "sung": "missing.f32"}),
        ):
            with self.subTest(message=message):
                rows[0]["files"] = invalid
                path.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError, message):
                    manifests(self.work)
