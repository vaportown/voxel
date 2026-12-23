"""Second transcription check for short mono Voxel utterances."""

from pathlib import Path
import re

if __package__:
    from .teacher import RATE, asset
else:
    from teacher import RATE, asset

REPO = "openai/whisper-tiny.en"
REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
PINS = {
    "config.json": "b5366317df280f79e6cc366f259f379674f81a8721d458acf2e00680ccb10b1d",
    "generation_config.json": "38744c19d5cede6ff4dab5079c6d6ddc02ca726960bbef208fb602ad5a030eab",
    "preprocessor_config.json": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
    "tokenizer.json": "5eb60cec1e77aeeb6869a2bb5a8e01a84c3fe5d072d75369343021fe6f5310d0",
    "model.safetensors": "db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad",
}


def normalize(text):
    # Keep contractions and possessives as a single word in the error counts.
    text = text.lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text))


def assets(folder):
    for name in PINS:
        limit = 152_000_000 if name == "model.safetensors" else 2_500_000
        asset(folder, name, repo=REPO, revision=REVISION, pins=PINS, max_bytes=limit)


def recognizer(work):
    """Load one CPU decoder. The returned function receives a 24 kHz f32 path."""
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    torch.set_num_threads(1)
    folder = Path(work) / "whisper"
    assets(folder)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    extract = WhisperFeatureExtractor.from_pretrained(folder, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, use_safetensors=True,
    ).cpu().eval()

    # Use the same band limit and sample grid as the CTC check. Whisper's
    # feature extractor expects PCM at its original level and pads to 30 s.
    kernel = np.sinc(np.arange(-48, 49) * 2 / 3) * np.hanning(97)
    kernel /= kernel.sum()

    @torch.inference_mode()
    def transcribe(path):
        size = Path(path).stat().st_size
        if size % 4 or not 4 * len(kernel) <= size <= 4 * RATE * 30:
            raise ValueError("Expected one complete float32 sentence of at most 30 seconds")
        pcm = np.fromfile(path, dtype="<f4", count=size // 4)
        if len(pcm) * 4 != size or not np.isfinite(pcm).all():
            raise ValueError("Incomplete or nonfinite PCM")
        filtered = np.convolve(pcm, kernel, mode="same")
        x = np.interp(np.arange(0, len(pcm), 1.5), np.arange(len(pcm)), filtered)
        features = extract(x.astype(np.float32), sampling_rate=16000,
                           return_attention_mask=True, return_tensors="pt")
        ids = model.generate(
            features.input_features, attention_mask=features.attention_mask,
            temperature=0.0, do_sample=False, num_beams=1, max_new_tokens=48,
            return_timestamps=False,
        )
        # Whisper reserves every ID from the end-of-text token onward for
        # control and time markers. The tokenizer treats timestamps as text.
        text_ids = [k for k in ids[0].tolist() if k < model.config.eos_token_id]
        return normalize(tokenizer.decode(text_ids))

    return transcribe
