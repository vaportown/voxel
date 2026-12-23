from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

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
    def test_replay_wav_uses_cache_and_creates_output_once(self):
        import numpy as np
        with TemporaryDirectory() as tmp, patch.object(vocoder, "predictor") as load:
            cache = Path(tmp)
            source, output = cache / "source.wav", cache / "output.wav"
            samples = np.arange(-500, 501, dtype="<i2")
            with wave.open(str(source), "wb") as clip:
                clip.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                clip.writeframes(samples.tobytes())

            def invert(x):
                self.assertEqual(x.dtype, np.float32)
                np.testing.assert_allclose(x, samples / 32767)
                return -x

            load.return_value = invert
            vocoder.convert(cache, source, output)
            with self.assertRaises(FileExistsError):
                vocoder.convert(cache, source, output)
            load.assert_called_once_with(cache)
            with wave.open(str(output), "rb") as clip:
                self.assertEqual(clip.getparams()[:4], (1, 2, 24000, len(samples)))
                self.assertEqual(clip.readframes(len(samples)), (-samples).tobytes())

    def test_reject_invalid_replay_before_loading_weights(self):
        with TemporaryDirectory() as tmp, patch.object(vocoder, "predictor") as load:
            cache = Path(tmp)
            source, output = cache / "source.wav", cache / "output.wav"
            for channels, width, rate, count, byte in [
                    (1, 2, 24000, 720001, 1), (1, 2, 24000, 480, 0),
                    (2, 2, 24000, 480, 1), (1, 1, 24000, 480, 1), (1, 2, 16000, 480, 1)]:
                with wave.open(str(source), "wb") as clip:
                    clip.setparams((channels, width, rate, 0, "NONE", "not compressed"))
                    clip.writeframes(bytes([byte]) * (count * channels * width))
                with self.assertRaises(ValueError):
                    vocoder.convert(cache, source, output)
            with wave.open(str(source), "wb") as clip:
                clip.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                clip.writeframes(b"x" * 1024)
            valid = source.read_bytes()
            for data in (b"junk", valid[:-2], b"xxxx" + valid[4:],
                         valid[:40] + (1026).to_bytes(4, "little") + valid[44:]):
                source.write_bytes(data)
                with self.assertRaises(ValueError):
                    vocoder.convert(cache, source, output)
            self.assertFalse(output.exists())
            load.assert_not_called()

    def test_replay_speech_timing_command_with_stub_decoder(self):
        import numpy as np
        from . import protect
        with TemporaryDirectory() as tmp, patch.object(vocoder, "predictor", return_value=lambda x: -x / 2):
            root = Path(tmp)
            events, source = root / "events.json", root / "source.wav"
            subprocess.run(["node", Path(__file__).with_name("protect.mjs"),
                            "Please put the box on the table.", events], check=True)
            timing = json.loads(events.read_bytes())
            samples = np.random.default_rng(38).integers(-6000, 6000, timing["samples"], dtype="<i2")
            with wave.open(str(source), "wb") as clip:
                clip.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                clip.writeframes(samples.tobytes())
            x = samples.astype(np.float32) / 32767
            for mode in protect.MODES:
                output = root / (mode + ".wav")
                flags = [] if mode == "pr1" else ["--mode", mode]
                vocoder.main([str(root), str(source), str(output), "--events", str(events), *flags])
                with wave.open(str(output), "rb") as clip:
                    self.assertEqual(clip.getnframes(), len(samples))
                    actual = clip.readframes(len(samples))
                y = protect.restore(x, -x / 2, timing["events"], mode)
                self.assertEqual(actual, np.rint(y * 32767).astype("<i2").tobytes())

    def test_reject_invalid_timing_before_loading_weights(self):
        with TemporaryDirectory() as tmp, patch.object(vocoder, "predictor") as load:
            root = Path(tmp)
            source, output, timing = root / "source.wav", root / "out.wav", root / "events.json"
            with wave.open(str(source), "wb") as clip:
                clip.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                clip.writeframes(b"x" * 4800)
            valid = dict(rate=24000, samples=2400, events=[[.01, .02, "burst"]])
            for change in (dict(rate=16000), dict(samples=2399), dict(events=None), dict(events=[[]]),
                           dict(events=[[0, .08, "closure"], [.02, .05, "burst"]]),
                           dict(events=[[False, .02, "burst"]]), dict(events=[[0, .10, "vowel"]]),
                           dict(events=[[0, .101, "fricative"]]), dict(events=[[.01, float("nan"), "burst"]])):
                timing.write_text(json.dumps(valid | change))
                with self.assertRaises(ValueError):
                    vocoder.convert(root, source, output, events=timing)
            with self.assertRaises(ValueError):
                vocoder.convert(root, source, output, mode="pr3")
            load.assert_not_called()
            self.assertFalse(output.exists())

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
