from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

from . import vocoder


class VocosAssets(unittest.TestCase):
    def test_both_pinned_files_and_sizes(self):
        work = Path("scratch")
        folder = work / "vocoder"
        with patch.object(vocoder.teacher, "asset", side_effect=lambda p, n, **kw: p / n) as asset, \
                patch.object(Path, "stat", autospec=True) as stat:
            stat.side_effect = lambda path: type("Stat", (), {"st_size": vocoder.SIZES[path.name]})
            self.assertEqual(vocoder.prefetch(work), folder)
            self.assertEqual(asset.call_count, 2)
            for name, size in vocoder.SIZES.items():
                asset.assert_any_call(folder, name, repo=vocoder.REPO, revision=vocoder.REVISION,
                                      pins=vocoder.PINS, max_bytes=size)
            stat.side_effect = None
            stat.return_value.st_size = 42
            with self.assertRaisesRegex(ValueError, "file size"):
                vocoder.prefetch(work)


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class VocosSpeech(unittest.TestCase):
    def test_padding_crop_and_active_level(self):
        import numpy as np
        for n in (480, 1024, 3083):
            pcm = np.full(n, .12, dtype=np.float32)
            pcm[:n//2] = 0
            original = pcm.copy()

            def decode(x):
                self.assertEqual(len(x), max(768, (n + 255) // 256 * 256))
                np.testing.assert_array_equal(x[:n], original)
                self.assertFalse(x[n:].any())
                x[n:] = 1  # Padding must be cropped before measuring the level.
                return x * .25

            y = vocoder._resynthesize(pcm, decode)
            self.assertEqual(y.dtype, pcm.dtype)
            np.testing.assert_array_equal(y, original)
            np.testing.assert_array_equal(pcm, original)

        gated = np.concatenate([np.ones(480), np.full(960, .0001)])
        self.assertAlmostEqual(vocoder._active_rms(gated), .75 ** .5, places=7)

    def test_peak_guard_uses_one_gain(self):
        import numpy as np
        pcm = np.full(1024, .5, dtype=np.float32)
        impulse = np.zeros_like(pcm)
        impulse[500:502] = [2., -1.]
        y = vocoder._resynthesize(pcm, lambda x: impulse)
        np.testing.assert_allclose(y, impulse * .49)

    def test_invalid_take_or_decoder_output(self):
        import numpy as np
        x = np.ones(1024, dtype=np.float32)
        for bad in (x[None, :], x[:0], x.astype(float), x * 2, x * 0, x * np.nan):
            with self.assertRaises(ValueError):
                vocoder._resynthesize(bad, lambda _: self.fail("Unexpected decode"))
        for bad in (x[:1023], x[None, :], x * np.inf, x * 0):
            with self.assertRaises(ValueError):
                vocoder._resynthesize(x, lambda _: bad)

    @unittest.skipUnless(all(find_spec(n) for n in ("torch", "torchaudio", "vocos")), "CPU Vocos worker")
    def test_cpu_predictor_without_a_checkpoint(self):
        import numpy as np
        import torch
        from vocos import Vocos
        from vocos.feature_extractors import MelSpectrogramFeatures

        work = Path("scratch")
        folder = work / "vocoder"
        with patch.object(vocoder, "prefetch", return_value=folder), \
                patch.object(Vocos, "from_hparams", return_value=torch.nn.Identity()) as create, \
                patch.object(torch, "load", return_value={}) as load:
            render = vocoder.predictor(work)
            create.assert_called_once_with(str(folder / "config.yaml"))
            load.assert_called_once_with(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
            pcm = np.linspace(-.25, .25, 1300, dtype=np.float32)
            np.testing.assert_array_equal(render(pcm), pcm)
        mel = MelSpectrogramFeatures()
        self.assertEqual(mel.mel_spec.power, 1)
        features = mel(torch.zeros((1, 1024)))
        self.assertEqual(features.shape, (1, 100, 5))
        self.assertTrue(torch.isfinite(features).all())
