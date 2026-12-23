"""Fine-tune the speech network on aligned syllables and measured sung vowels."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from .experiment import fit
    from .teacher import asset, PINS
else:
    from experiment import fit
    from teacher import asset, PINS

HERE = Path(__file__).resolve().parent


def initialize(net, profile):
    """With zero columns for new inputs, the first prediction is the v2 model."""
    import torch
    if profile["version"] != 2 or len(profile["layers"]) != 3:
        raise ValueError("Expected the context speech profile")
    with torch.no_grad():
        for i, prepared in enumerate(profile["layers"]):
            layer = net[2*i]
            width = layer.in_features - (12 if i == 0 else 0)
            weights = torch.tensor(prepared["w"]).reshape(layer.out_features, width)
            layer.weight.zero_()
            layer.weight[:, :width].copy_(weights * prepared["s"])
            layer.bias.copy_(torch.tensor(prepared["b"]))


def run(work):
    work.mkdir(parents=True, exist_ok=True)

    def command(*args):
        subprocess.run(args, cwd=HERE, check=True)

    command("node", "song.mjs", work, "prepare")
    with ThreadPoolExecutor(max_workers=3) as pool:
        real = pool.submit(command, sys.executable, "real_vowels.py", work)
        for name in PINS:
            asset(work / "kokoro", name)
        teachers = [pool.submit(command, sys.executable, "experiment.py", work, str(i))
                    for i in range(2)]
        real.result()
        for job in teachers:
            job.result()
    command("node", "song.mjs", work, "features")
    base = json.loads((work / "initial.json").read_text())
    fit(work, initialize=lambda net: initialize(net, base))
    command("node", "song.mjs", work, "bench")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(command, sys.executable, "song_score.py", work, engine)
                for engine in ("ctc", "whisper")]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    run(Path(sys.argv[1]).resolve())
