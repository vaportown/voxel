from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training import adapt


class AdaptTest(unittest.TestCase):
    def test_skip_decoding_when_either_acoustic_check_regresses_or_ties(self):
        report = {name: dict(before=4., after=3.) for name in ("drills", "ordinary")}
        self.assertTrue(adapt.advance(report))
        for name in report:
            for after in (4., 5., float("nan")):
                alternative = deepcopy(report)
                alternative[name]["after"] = after
                self.assertFalse(adapt.advance(alternative))

    def test_reassemble_probe_and_reject_permutation(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            rows = [r for r in adapt.coda.examples() if r["split"] == "probe"]
            for engine in adapt.bench.ENGINES:
                for part in range(adapt.bench.PARTS):
                    shard = rows[part::adapt.bench.PARTS]
                    for row in shard:
                        text = row["text"][:-1].lower()
                        row[engine] = {"source": text, "fitted": text}
                    path = work / f"probe-{part}-{engine}.json"
                    adapt.bench.save(path, shard)
            result = adapt.combine(work, "probe")
            self.assertEqual(result["ctc"]["source"]["target_hits"], 24)
            self.assertEqual(result["whisper"]["paired"]["tied"], 24)
            adapt.bench.save(path, shard[::-1])
            with self.assertRaises(ValueError):
                adapt.combine(work, "probe")

    def test_replay_keeps_cached_probes_out_and_ids_dense(self):
        from importlib.util import find_spec
        if not find_spec("numpy"):
            self.skipTest("Requires NumPy")
        from unittest.mock import patch
        import numpy as np
        with TemporaryDirectory() as directory:
            work = Path(directory)
            cache = work / "cache"
            cache.mkdir()
            shape = dict(inputs=1, outputs=40, prefix=1,
                         train=dict(rows=2, frames=2, syllables=2),
                         probe=dict(rows=1, frames=1, syllables=1))
            adapt.bench.save(cache / "dimensions.json", shape)
            def data(folder, split, ids, feature):
                rows = np.zeros((len(ids), 44), dtype="<f4")
                rows[:, -2] = ids
                rows[:, 0] = feature
                rows.tofile(folder / (split + ".f32"))
            for folder, tag in ((work, 1), (cache, 2)):
                data(folder, "train", [0, 1], tag)
                data(folder, "probe", [2], tag + 10)
            with patch.object(adapt.replay.contacts, "assemble"), patch.object(
                adapt.replay, "fingerprint", return_value=adapt.replay.CONTACTS_INPUTS
            ):
                adapt.replay.combine(work, cache, shape)
            self.assertEqual(shape["train"]["rows"], 4)
            self.assertEqual(shape["probe"]["rows"], 2)
            train = np.fromfile(work / "train.f32", dtype="<f4").reshape(-1, 44)
            probe = np.fromfile(work / "probe.f32", dtype="<f4").reshape(-1, 44)
            self.assertEqual(train[:, 0].tolist(), [2, 2, 1, 1])
            self.assertEqual(probe[:, 0].tolist(), [11, 12])
            self.assertEqual(probe[:, -2].tolist(), [4, 5])

    def test_continuation_requires_the_pilot_for_both_fit_and_scoring(self):
        from unittest.mock import patch
        from hashlib import sha256
        with TemporaryDirectory() as directory:
            work = Path(directory)
            previous = work / "previous"
            previous.mkdir()
            shape = {"freshDrillProbes": 22, "drillProbes": 34}
            adapt.bench.save(work / "dimensions.json", shape)
            for operation in (adapt.ridge.fit, adapt.score):
                with self.assertRaisesRegex(ValueError, "--previous"):
                    operation(work)
                (previous / "adapted.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "75-pronunciation"):
                    operation(work, previous)
            with self.assertRaisesRegex(ValueError, "only for the continuation"):
                adapt.replay.reference({"drillProbes": 12}, previous)
            with patch.dict(adapt.replay.PILOT, {"adapted.json": sha256(b"{}").hexdigest()}):
                self.assertEqual(adapt.replay.reference(shape, previous), {})

    def test_heldout_sentences_are_fresh_and_need_no_teacher(self):
        from unittest.mock import patch
        prompts = adapt.load(Path(__file__).parent, "heldout")
        self.assertEqual(len(prompts), 50)
        normalize = lambda s: s[:-1].replace("-", " ").lower()
        lines = {normalize(s) for s in prompts}
        self.assertEqual(len(lines), 50)
        for row in adapt.bench.corpus() + adapt.coda.examples():
            self.assertNotIn(normalize(row["text"]), lines)
        for group in ("unseen", "novel", "conversation", "extended"):
            for row in adapt.load(Path(__file__).parent, group):
                self.assertNotIn(normalize(row["text"]), lines)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            adapt.bench.save(work / "ridge.json", {"shape": {"drillProbes": 12}})
            with patch.object(adapt.teacher, "asset") as asset:
                with self.assertRaisesRegex(ValueError, "continuation"):
                    adapt.score(work, heldout=True)
                asset.assert_not_called()

    def test_phrase_fit_requires_the_continuation_before_teacher_downloads(self):
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            work = Path(directory)
            with patch.object(adapt.teacher, "asset") as asset, patch.object(adapt, "command") as node:
                for previous in (None, work):
                    with self.assertRaisesRegex(ValueError, "separate"):
                        adapt.run(work, None, previous, phrases=True)
                node.assert_not_called()
                asset.assert_not_called()
            shape = dict(freshDrillProbes=22, drillProbes=34, phraseProbes=24)
            with self.assertRaisesRegex(ValueError, "34 saved drill"):
                adapt.replay.reference(dict(phraseProbes=24), None)
            with self.assertRaisesRegex(ValueError, "--previous"):
                adapt.replay.reference(shape, None)
            (work / "adapted.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "300-pronunciation"):
                adapt.replay.reference(shape, work)

    def test_phrase_worker_uses_matched_teacher_rows_and_rejects_reordering(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        with TemporaryDirectory() as directory:
            work = Path(directory)
            groups = adapt.load(Path(__file__).parent, "phrases")["probe"]
            rows = [dict(text=t, target=w, files=["source", "fitted"])
                    for w, lines in groups.items() for t in lines]
            manifest = [dict(text="Training.", split="train")]
            manifest += [dict(text=r["text"], split="probe") for r in rows]
            adapt.bench.save(work / "manifest.json", manifest)
            for split in adapt.splits(False, phrases=True):
                adapt.bench.save(work / (split + ".json"), rows if split == "phrases" else [])

            def transcribe(path):
                if path.name.endswith("-teacher.f32"):
                    i = int(path.name.split("-")[0])
                    return manifest[i]["text"][:-1]
                return "other"

            engine = SimpleNamespace(recognizer=lambda _: transcribe)
            with patch.object(adapt.bench, "ENGINES", {"mock": engine}):
                for i in range(adapt.bench.PARTS):
                    adapt.worker(work, i, phrases=True)
                metrics = adapt.combine(work, "phrases")["mock"]
                self.assertEqual(metrics["teacher"]["target_hits"], 24)
                self.assertEqual(metrics["teacher"]["word_edits"], 0)
                self.assertEqual(metrics["fitted"]["target_hits"], 0)
                self.assertEqual(metrics["paired"]["tied"], 24)
                adapt.bench.save(work / "manifest.json", manifest[::-1])
                with self.assertRaisesRegex(ValueError, "Misaligned"):
                    adapt.worker(work, 0, phrases=True)

    def test_wrong_plan_stops_before_teacher_downloads(self):
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "plan.json").write_text("[]")
            with patch.object(adapt, "command"), patch.object(adapt.teacher, "asset") as asset:
                with self.assertRaisesRegex(ValueError, "plan.json"):
                    adapt.run(work, None, work / "previous")
                asset.assert_not_called()

    def test_cache_digest_tracks_inputs_and_order_but_not_acoustic_targets(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            for split in ("train", "probe"):
                for part in (0, 1):
                    (cache / f"{split}-{part}.f32").write_bytes(b"a" * 176)
            initial = adapt.replay.fingerprint(cache, 1)
            path = cache / "probe-1.f32"
            path.write_bytes(b"a" * 4 + b"b" * 160 + b"a" * 12)
            self.assertEqual(adapt.replay.fingerprint(cache, 1), initial)
            path.write_bytes(b"b" * 176)
            self.assertNotEqual(adapt.replay.fingerprint(cache, 1), initial)
            path.write_bytes(b"b")
            with self.assertRaises(ValueError):
                adapt.replay.fingerprint(cache, 1)
