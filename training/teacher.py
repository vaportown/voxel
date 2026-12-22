"""Generate supervised speech and phone boundaries in a private scratch directory."""

from hashlib import file_digest
from itertools import accumulate
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

REPO = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
PINS = {
    "config.json": "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
    "kokoro-v1_0.pth": "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4",
    "voices/bf_emma.pt": "d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701",
}
RATE = 24_000
VOWELS = frozenset("aeiouɑɒæɔəɛɜɪʌʊɐᵻᵊAIOQWY")


def asset(cache, name, *, repo=REPO, revision=REVISION, pins=PINS, max_bytes=350000000):
    expected = pins.get(name)
    if not expected or not revision:
        raise ValueError(f"Missing model revision or SHA-256 pin for {name}")
    path = cache / name
    path.parent.mkdir(parents=True, exist_ok=True)

    def verify(candidate):
        with candidate.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}. Refusing to load it.")

    if path.exists():
        verify(path)
    else:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            partial = Path(temp.name)
        try:
            subprocess.run([
                "curl", "-q", "--fail", "--silent", "--show-error", "--location",
                "--proto", "=https", "--proto-redir", "=https", "--retry", "2",
                "--connect-timeout", "15", "--max-time", "240", "--max-filesize", str(max_bytes),
                "--output", str(partial), f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
            ], check=True)
            verify(partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return str(path)


def boundaries(words, durations, seconds, speech=False):
    # The first and last predictions are sentence markers. The decoder
    # centers its signal three 600-sample units into the leading marker.
    count = sum(len(word) + 1 for word in words)  # spaces and final period
    if len(durations) != count + 2 or any(d <= 0 for d in durations):
        raise ValueError("Kokoro duration count or values disagree with the phonemes")
    times = [max(0, d - 3) * 600 / RATE for d in accumulate(durations[:-1])]
    spans = []
    base = 0
    for word in words:
        end = base + len(word)
        vowels = [base + j for j, char in enumerate(word) if char in VOWELS]
        if not vowels:
            raise ValueError(f"Missing vowel in {word!r}")
        first, last = vowels[0], vowels[-1] + 1
        while first > base and word[first - base - 1] in "ˈˌ":
            first -= 1
        while last < end and word[last - base] == "ː":
            last += 1
        # Assign half of each space to each neighbour, preserving any
        # anticipatory consonant at the beginning of the first word.
        start = spans[-1][3] if spans else max(0, times[0] - 0.03)
        # A sentence-final period can carry a long pause. Exclude it
        # when supervising speech durations. Keep the original vowel
        # experiment reproducible.
        stop = times[end] if speech and end == count - 1 else (times[end] + times[end + 1]) / 2
        if not 0 <= start <= times[first] < times[last] <= stop <= seconds:
            raise ValueError(f"Invalid vowel timing in {word!r}")
        spans.append([start, times[first], times[last], stop])
        base = end + 1
    return spans


def synthesizer(dest, speed):
    cache = dest / "kokoro"
    config = asset(cache, "config.json")
    checkpoint = asset(cache, "kokoro-v1_0.pth")
    style = asset(cache, "voices/bf_emma.pt")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=str(cache),
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import numpy as np
    import torch
    from kokoro import KModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = KModel(repo_id=REPO, config=config, model=checkpoint).cpu().eval()
    voice = torch.load(style, map_location="cpu", weights_only=True)

    def synthesize(sentence):
        unknown = set(sentence).difference(model.vocab)
        if unknown or len(sentence) > min(510, len(voice)):
            raise ValueError(f"Invalid Kokoro input, length {len(sentence)}, unknown {sorted(unknown)}")
        torch.manual_seed(421)
        with torch.inference_mode():
            out = model(sentence, voice[len(sentence) - 1], speed, return_output=True)
        samples = out.audio.cpu().numpy().squeeze().astype(np.float32)
        if samples.ndim != 1 or not np.isfinite(samples).all() or not samples.any():
            raise ValueError("Expected finite, non-silent mono Kokoro audio")
        durations = out.pred_dur.reshape(-1).tolist()
        return samples, durations

    return synthesize


def main(dest, speech=False):
    corpus = json.loads(Path(__file__).with_name("corpus.json").read_text(encoding="utf8"))
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("Expected a nonempty corpus array")
    synthesize = synthesizer(dest, 0.83)
    rows = []
    for index, row in enumerate(corpus):
        try:
            words = [word["phones"] for word in row["words"]]
            if row["split"] not in ("train", "test") or not words or any(
                not word or any(c.isspace() for c in word) for word in words
            ):
                raise ValueError("Expected split and nonempty phoneme strings")
            sentence = " ".join(words) + "."
            samples, durations = synthesize(sentence)
            rows.append(boundaries(words, durations, len(samples) / RATE, speech))
            np.save(dest / f"{index}.npy", samples, allow_pickle=False)
        except Exception as exc:
            raise RuntimeError(f"Kokoro corpus row {index} failed: {exc}") from exc
    filename = "speech-times.json" if speech else "times.json"
    (dest / filename).write_text(json.dumps(rows, allow_nan=False), encoding="utf8")
    print(f"Prepared {len(rows)} bf_emma phrases at {RATE} Hz")


if __name__ == "__main__":
    if len(sys.argv) != 2 and not (len(sys.argv) == 3 and sys.argv[2] == "--speech"):
        sys.exit("Usage: python training/teacher.py OUTPUT_DIRECTORY [--speech]")
    try:
        main(Path(sys.argv[1]), len(sys.argv) == 3)
    except Exception as exc:
        sys.exit(f"Kokoro teacher failed: {exc}")
