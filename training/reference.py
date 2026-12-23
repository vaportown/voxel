"""Run Kokoro's British English text pipeline on the fixed challenge sentences."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

if __package__:
    from . import teacher
else:
    import teacher


def challenge(confirm=False, student=False):
    rows = json.loads(Path(__file__).with_name("challenge.json").read_text(encoding="utf8"))
    if confirm or student:
        file = "generalization.json" if student else "confirm.json"
        rows = rows[:12] + json.loads(Path(__file__).with_name(file).read_text(encoding="utf8"))
    if [r["split"] for r in rows] != ["validation"] * 12 + ["test"] * 32:
        raise ValueError("Expected 12 validation sentences followed by 32 test sentences")
    texts = [row["text"] for row in rows]
    if any(not s.strip() for s in texts) or len(set(texts)) != len(texts):
        raise ValueError("Expected distinct, nonempty challenge sentences")
    return texts


def utterance(pipeline, voice, text):
    # load_voice splits string names on commas and recognizes local .pt paths.
    chunks = list(pipeline(text, voice=str(voice), speed=1.0))
    if len(chunks) != 1 or not 0 < len(chunks[0].phonemes) < 510:
        raise ValueError("Expected one complete Kokoro utterance")
    result = chunks[0]
    if not result.tokens or any(t.text.isalpha() and not t.phonemes for t in result.tokens):
        raise ValueError("Kokoro skipped a word")
    return result


def british(work):
    # Misaki tries to install a missing spaCy pipeline. Check the same
    # package before initializing it, and keep hub access disabled.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if version("en-core-web-sm") != "3.7.1":
        raise RuntimeError("Install en_core_web_sm 3.7.1 before generating references")
    import numpy as np
    import torch
    import spacy
    from kokoro import KModel, KPipeline

    if not spacy.util.is_package("en_core_web_sm"):
        raise RuntimeError("Missing the local spaCy English model")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cache = work / "kokoro"
    config = teacher.asset(cache, "config.json")
    checkpoint = teacher.asset(cache, "kokoro-v1_0.pth")
    voice = teacher.asset(cache, "voices/bf_emma.pt")
    model = KModel(repo_id=teacher.REPO, config=config, model=checkpoint).cpu().eval()
    pipeline = KPipeline(lang_code="b", repo_id=teacher.REPO, model=model, trf=False)

    def synthesize(text):
        torch.manual_seed(421)
        with torch.inference_mode():
            result = utterance(pipeline, voice, text)
        pcm = result.audio.cpu().numpy().squeeze().astype("<f4", copy=False)
        if pcm.ndim != 1 or not np.isfinite(pcm).all() or not pcm.any():
            raise ValueError("Expected finite, non-silent mono Kokoro audio")
        return result.phonemes, pcm.tobytes()

    return synthesize


def run(work, confirm=False, student=False):
    texts = challenge(confirm, student)
    work.mkdir(parents=True, exist_ok=True)
    synthesize = british(work)
    manifest = []
    for i, text in enumerate(texts):
        phones, pcm = synthesize(text)
        (work / f"reference-{i}.f32").write_bytes(pcm)
        manifest.append({"text": text, "phones": phones})
    (work / "reference.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(f"Generated {len(manifest)} bf_emma references at {teacher.RATE} Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("work", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--student", action="store_true", help="Use the generalization test sentences.")
    group.add_argument("--confirm", action="store_true", help="Use the test sentences in confirm.json.")
    args = parser.parse_args()
    run(args.work.resolve(), args.confirm, args.student)
