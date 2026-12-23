"""Run an independent, greedy CTC transcription check on generated audio."""
from itertools import groupby
import json
from pathlib import Path
import sys

if __package__:
    from .teacher import asset
else:
    from teacher import asset

REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
PINS = {
    "config.json": "d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3",
    "vocab.json": "19727f8944fe6459fc3f240ae2c198395b740f6a029bd23e06656266b83bcf64",
    "model.safetensors": "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a",
}


def assets(folder):
    for name in PINS:
        asset(folder, name, repo="facebook/wav2vec2-base-960h", revision=REVISION,
              pins=PINS, max_bytes=380000000)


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


def recognizer(work):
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
    def forward(path):
        pcm = np.fromfile(path, dtype="<f4")
        filtered = np.convolve(pcm, kernel, mode="same")
        x = np.interp(np.arange(0, len(pcm), 1.5), np.arange(len(pcm)), filtered)
        x = (x - x.mean()) / np.sqrt(x.var()+1e-7)
        return model(torch.tensor(x, dtype=torch.float32)[None, :]).logits

    def recognize(path):
        return decode(forward(path).argmax(-1)[0].tolist(), symbols)

    vocab = {symbol: index for index, symbol in symbols.items()}

    @torch.inference_mode()
    def loss(path, reference):
        ids = [vocab[c] for c in reference.upper().replace(" ", "|")]
        if not ids:
            raise ValueError("Empty recognition target")
        logits = forward(path).log_softmax(-1).transpose(0, 1)
        return torch.nn.functional.ctc_loss(
            logits, torch.tensor(ids), [len(logits)], [len(ids)], blank=vocab["<pad>"]
        ).item()

    @torch.inference_mode()
    def compare(path, words):
        # Use one forward pass for both candidate spellings and for open
        # decoding. Sum over the whole spelling to avoid length normalization.
        raw = forward(path)
        transcript = decode(raw.argmax(-1)[0].tolist(), symbols)
        logits = raw.log_softmax(-1).transpose(0, 1)
        losses = []
        for word in words:
            ids = torch.tensor([vocab[c] for c in word.upper()])
            losses.append(torch.nn.functional.ctc_loss(
                logits, ids, [len(logits)], [len(ids)], blank=vocab["<pad>"],
                reduction="sum",
            ).item())
        return transcript, losses

    recognize.compare = compare
    recognize.loss = loss
    return recognize


def measure(recognize, rows):
    words = chars = word_errors = char_errors = 0
    for text, path in rows:
        ref = text[:-1].lower()
        transcript = recognize(path)
        words += len(ref.split())
        chars += len(ref)
        word_errors += distance(ref.split(), transcript.split())
        char_errors += distance(ref, transcript)
    if not words:
        raise ValueError("Missing recognition examples")
    return dict(words=words, word_edits=word_errors, characters=chars, character_edits=char_errors)


def run(work):
    recognize = recognizer(work)
    results = {}
    rows = json.loads((work / "sentences.json").read_text())
    for name in ("teacher", "original", "articulation", "rhythm", "contextual"):
        samples = [(row["text"], work / f"{i}-{name}.f32")
                   for i, row in enumerate(rows) if row["split"] == "test"]
        results[name] = measure(recognize, samples)
        print(name, results[name])
    (work / "recognition.json").write_text(json.dumps(results, indent=2))


def variants(work):
    """Choose on a subset of training sentences, then evaluate once on test."""
    recognize = recognizer(work)
    candidates = json.loads((work / "variants.json").read_text())

    def evaluate(variant, split):
        return measure(recognize, [(r["text"], work / r["file"])
                                   for r in variant["rows"] if r["split"] == split])

    scores = {}
    for variant in candidates:
        name = variant["name"]
        scores[name] = dict(clipped=variant["clipped"], codas=variant["codas"],
                            calibration=evaluate(variant, "train"))
        print(name, scores[name])

    def rank(variant):
        score = scores[variant["name"]]["calibration"]
        return score["character_edits"], score["word_edits"]

    best = min(candidates, key=rank)
    for v in candidates:
        if v is best or v["name"] == "current":
            scores[v["name"]]["test"] = evaluate(v, "test")
    data = json.dumps(dict(selected=best["name"], scores=scores), indent=2)
    print(data)
    (work / "variants-metrics.json").write_text(data)


if __name__ == "__main__":
    fn = variants if sys.argv[2:] == ["--variants"] else run
    fn(Path(sys.argv[1]).resolve())
