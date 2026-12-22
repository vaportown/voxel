"""Run an independent, greedy CTC transcription check on generated audio."""
from hashlib import file_digest
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys

REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
PINS = {
    "config.json": "d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3",
    "vocab.json": "19727f8944fe6459fc3f240ae2c198395b740f6a029bd23e06656266b83bcf64",
    "model.safetensors": "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a",
}


def assets(folder):
    folder.mkdir(exist_ok=True)
    for name, digest in PINS.items():
        path = folder / name
        if not path.exists():
            subprocess.run(["curl", "-q", "--fail", "-sSL", "--proto", "=https",
                            "--max-time", "60", "--max-filesize", "380000000",
                            "--output", str(path),
                            f"https://huggingface.co/facebook/wav2vec2-base-960h/resolve/{REVISION}/{name}"],
                           check=True)
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Digest mismatch for {name}")


def distance(reference, actual):
    row = list(range(len(actual)+1))
    for i, a in enumerate(reference):
        next_row = [i+1]
        for j, b in enumerate(actual):
            next_row.append(min(row[j+1]+1, next_row[j]+1, row[j]+int(a != b)))
        row = next_row
    return row[-1]


def decode(ids, symbols):
    return "".join(symbols[k] for k, _ in groupby(ids) if k >= 4).replace("|", " ").strip().lower()


def run(work):
    import numpy as np
    import torch
    from transformers import Wav2Vec2ForCTC
    torch.set_num_threads(1)
    folder = work / "recognizer"
    assets(folder)
    model = Wav2Vec2ForCTC.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()
    symbols = {v: k for k, v in json.loads((folder / "vocab.json").read_text()).items()}
    # Band-limit 24 kHz PCM, then sample at the recognizer's 16 kHz.
    kernel = np.sinc(np.arange(-48, 49)*2/3) * np.hanning(97)
    kernel /= kernel.sum()

    @torch.inference_mode()
    def recognize(path):
        pcm = np.fromfile(path, dtype="<f4")
        filtered = np.convolve(pcm, kernel, mode="same")
        x = np.interp(np.arange(0, len(pcm), 1.5), np.arange(len(pcm)), filtered)
        x = (x - x.mean()) / np.sqrt(x.var()+1e-7)
        logits = model(torch.tensor(x, dtype=torch.float32)[None, :]).logits
        return decode(logits.argmax(-1)[0].tolist(), symbols)

    results = {}
    rows = json.loads((work / "sentences.json").read_text())
    for name in ("teacher", "original", "articulation", "rhythm", "contextual"):
        words = chars = word_errors = char_errors = 0
        pairs = []
        for i, row in enumerate(rows):
            if row["split"] != "test":
                continue
            ref = row["text"][:-1].lower()
            transcript = recognize(work / f"{i}-{name}.f32")
            pairs.append([ref, transcript])
            words += len(ref.split())
            chars += len(ref)
            word_errors += distance(ref.split(), transcript.split())
            char_errors += distance(ref, transcript)
        summary = dict(words=words, word_edits=word_errors, characters=chars, character_edits=char_errors)
        print(name, summary)
        results[name] = dict(**summary, pairs=pairs)
    (work / "recognition.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
