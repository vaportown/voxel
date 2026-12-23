"""Prepare 800 ms VocalSet training windows in the experiment directory.

VocalSet 1.0, Wilkins, Seetharaman, Wahl, and Pardo. CC BY 4.0.
https://zenodo.org/records/1193957
"""

import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .vocalset import RATE, SPLIT, notes, recordings
else:
    from vocalset import RATE, SPLIT, notes, recordings


def run(work):
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    singers = {s for s, split in SPLIT.items() if split == "train"}
    for singer, _, ipa, audio in recordings(work, split="train"):
        if singer not in singers:
            raise ValueError("Only training singers may contribute vowels")
        for pitch, pcm in notes(audio, audio=True):
            if pcm.shape != (RATE * 4 // 5,):
                raise ValueError("Expected an 800 ms mono vowel")
            rms = np.sqrt(np.mean(pcm ** 2))
            if not np.isfinite(rms) or rms <= 0:
                raise ValueError("Expected finite non-silent audio")
            name = f"vowel-{len(rows)}.f32"
            (pcm * (0.075 / rms)).astype("<f4").tofile(work / name)
            rows.append(dict(pitch=pitch, ipa=ipa, singer=singer, file=name))
    if {row["singer"] for row in rows} != singers:
        raise ValueError("Missing VocalSet training singer")
    (work / "real.json").write_text(json.dumps(rows, allow_nan=False) + "\n")
    print(f"Prepared {len(rows)} windows from {len(singers)} training singers")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
