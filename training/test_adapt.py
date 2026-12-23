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
            with patch.object(adapt.replay.contacts, "assemble"):
                adapt.replay.combine(work, cache, shape)
            self.assertEqual(shape["train"]["rows"], 4)
            self.assertEqual(shape["probe"]["rows"], 2)
            train = np.fromfile(work / "train.f32", dtype="<f4").reshape(-1, 44)
            probe = np.fromfile(work / "probe.f32", dtype="<f4").reshape(-1, 44)
            self.assertEqual(train[:, 0].tolist(), [2, 2, 1, 1])
            self.assertEqual(probe[:, 0].tolist(), [11, 12])
            self.assertEqual(probe[:, -2].tolist(), [4, 5])
