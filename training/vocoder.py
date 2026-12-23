"""Benchmark Vocos 0.1.0 copy synthesis on the final mono 24 kHz speech signal."""
from pathlib import Path

if __package__:
    from . import teacher
else:
    import teacher


REPO = "charactr/vocos-mel-24khz"
REVISION = "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21"
PINS = {
    "config.yaml": "da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc",
    "pytorch_model.bin": "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a",
}
SIZES = {"config.yaml": 461, "pytorch_model.bin": 54365991}
HOP = 256


def prefetch(work):
    folder = Path(work) / "vocoder"
    for name, size in SIZES.items():
        path = teacher.asset(folder, name, repo=REPO, revision=REVISION, pins=PINS, max_bytes=size)
        if Path(path).stat().st_size != size:
            raise ValueError(f"Unexpected Vocos file size for {name}")
    return folder


def _active_rms(x):
    import numpy as np
    # Use the same 20 ms windows, 10 ms hop and 42 dB gate as equal_edges.
    frames = np.lib.stride_tricks.sliding_window_view(x, 480)[::240]
    energy = np.mean(frames ** 2, axis=1)
    peak = energy.max()
    if not peak > 0:
        raise ValueError("Silent Vocos signal")
    return np.sqrt(energy[energy >= peak * 10 ** -4.2].mean())


def _resynthesize(pcm, decode):
    import numpy as np
    if (not isinstance(pcm, np.ndarray) or pcm.dtype != np.float32 or pcm.ndim != 1
            or len(pcm) < 480 or not np.isfinite(pcm).all() or np.abs(pcm).max() > 1):
        raise ValueError("Expected mono float32 speech at 24 kHz")
    level = _active_rms(pcm.astype(np.float64))
    # Centered 1024-point STFT needs more than 512 samples for reflection.
    # Its inverse returns a whole number of hops. Pad only the right edge.
    length = max(3 * HOP, len(pcm) + (-len(pcm)) % HOP)
    audio = decode(np.pad(pcm, (0, length - len(pcm))))
    if audio.shape != (length,) or audio.dtype != np.float32 or not np.isfinite(audio).all():
        raise ValueError("Invalid Vocos reconstruction")
    y = audio[:len(pcm)].astype(np.float64)
    # One gain per take keeps the envelope intact even when the peak
    # constraint prevents an exact match of active RMS.
    gain = min(level / _active_rms(y), .98 / np.abs(y).max())
    return (y * gain).astype(np.float32)


def predictor(work):
    import torch
    from vocos import Vocos

    torch.set_num_threads(1)
    folder = prefetch(work)
    # Use the official centered, 100-channel log-magnitude mel front end.
    # The pinned config selects only the mel model, with no EnCodec weights.
    model = Vocos.from_hparams(str(folder / "config.yaml"))
    weights = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)

    @torch.inference_mode()
    def decode(padded):
        result = model(torch.from_numpy(padded)[None, :])
        if result.shape != (1, len(padded)):
            raise ValueError("Unexpected Vocos batch or length")
        return result[0].numpy()

    return lambda pcm: _resynthesize(pcm, decode)


def convert(cache, source, output):
    """Process one 24 kHz mono PCM16 replay, retaining its exact sample count."""
    import wave
    import numpy as np

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists at {output}")
    with source.open("rb") as file:
        # Limit the container scan as well as the audio, allowing 64 KiB of metadata.
        size = source.stat().st_size
        if size > 30 * 24000 * 2 + 65536:
            raise ValueError("WAV file exceeds the replay size limit")
        header = file.read(12)
        if len(header) != 12 or int.from_bytes(header[4:8], "little") + 8 != size:
            raise ValueError("Incomplete WAV container")
        file.seek(0)
        try:
            with wave.open(file, "rb") as clip:
                frames = clip.getnframes()
                if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (1, 2, 24000):
                    raise ValueError("Expected mono 24 kHz PCM16")
                if not 480 <= frames <= 30 * 24000:
                    raise ValueError("Expected 20 ms to 30 seconds of audio")
                raw = clip.readframes(frames + 1)
        except (EOFError, RuntimeError, wave.Error) as e:
            raise ValueError("Invalid WAV container") from e
    if len(raw) != 2 * frames:
        raise ValueError("Incomplete PCM16 frames")
    # Match the symmetric 32767 scale in wav.mjs and field_demo.py.
    pcm = np.maximum(-1., np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767)
    if not pcm.any():
        raise ValueError("Silent WAV input")
    y = predictor(cache)(pcm)
    if y.shape != pcm.shape or not np.isfinite(y).all() or not 0 < np.abs(y).max() <= 1:
        raise ValueError("Invalid Vocos output")
    with output.open("xb") as file, wave.open(file, "wb") as clip:
        clip.setparams((1, 2, 24000, frames, "NONE", "not compressed"))
        clip.writeframes(np.rint(y * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=convert.__doc__)
    parser.add_argument("cache", type=Path, metavar="CACHE")
    parser.add_argument("source", type=Path, metavar="SOURCE.wav")
    parser.add_argument("output", type=Path, metavar="OUTPUT.wav")
    args = parser.parse_args()
    try:
        convert(args.cache, args.source, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
