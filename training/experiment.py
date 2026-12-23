"""Build paired 10 ms targets on CPU. Keep audio and teacher files in scratch."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from .conversation import intervals
    from .teacher import PINS, asset, synthesizer
else:
    from conversation import intervals
    from teacher import PINS, asset, synthesizer

HERE = Path(__file__).resolve().parent


def labels(work, part, parts=2, *, tokens=False, bounds=None):
    import numpy as np
    synth = synthesizer(work, 1.0)
    rows = json.loads((work / "manifest.json").read_text())
    start, end = bounds or (0, len(rows))
    for index in range(start+part, end, parts):
        row = rows[index]
        pcm, frames = synth(row["input"])
        energy = (pcm[:len(pcm)//240*240].reshape(-1, 240)**2).mean(axis=1)
        end = (1 + int(np.flatnonzero(energy > energy.max()*10**(-4.2))[-1])) / 100
        durations = intervals(row, frames, end)
        # The interval helper accounts for token offset, spaces, and punctuation.
        at = max(0, frames[0] - 3) * .025
        spans = []
        for onset, vowel, coda in durations:
            finish = at + onset + vowel + coda
            spans.append([at, at+onset, at+onset+vowel, finish])
            at = finish
        (work / f"{index}-alignment.json").write_text(json.dumps(spans, allow_nan=False))
        if tokens:
            edges = np.r_[max(0, frames[0]-3), frames[1:-1]].cumsum() * .025
            (work / f"{index}-edges.json").write_text(json.dumps(edges.tolist(), allow_nan=False))
        pcm.astype("<f4").tofile(work / f"{index}-teacher.f32")
        if (index//parts+1) % 10 == 0:
            print(f"Worker {part} aligned {index//parts+1} examples")


def fit(work, expanded=False, initialize=None):
    import torch
    import numpy as np
    torch.manual_seed(917)
    torch.set_num_threads(1)
    shape = json.loads((work / "dimensions.json").read_text())
    n, m = shape["inputs"], shape["outputs"]
    rows = torch.from_numpy(np.fromfile(work / "examples.f32", dtype="<f4").reshape(-1, n+m))
    if len(rows) < 1000 or not torch.isfinite(rows).all():
        raise ValueError("Expected a nonempty finite training set")
    version = shape.get("version", 1)
    name = "contour"
    if expanded:
        # Same examples, targets, seed, and schedule with the original inputs.
        n = shape["prefix"]
        version = 1
        name = "expanded"
    x = rows[:, :n]
    y = (rows[:, -m:].clamp(-105, 0) + 60) / 20
    net = torch.nn.Sequential(torch.nn.Linear(n, 80), torch.nn.SiLU(),
                              torch.nn.Linear(80, 64), torch.nn.SiLU(), torch.nn.Linear(64, m))
    if initialize is not None:
        if version != 3 or expanded:
            raise ValueError("Expected pitch-conditioned singing examples")
        initialize(net)
        name = "song"
        epochs, decay, lr, size = 26, 20, .0014, 512
    else:
        epochs, decay, lr, size = 70, 50, .004, 256
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    for epoch in range(epochs):
        if epoch == decay:
            optimizer.param_groups[0]["lr"] = lr / 4
        for batch in torch.randperm(len(rows)).split(size):
            optimizer.zero_grad()
            error = net(x[batch]) - y[batch]
            loss = (error**2 + .18*error.abs()).mean()
            loss.backward()
            optimizer.step()
    layers = []
    with torch.no_grad():
        for layer in net:
            if isinstance(layer, torch.nn.Linear):
                scale = layer.weight.abs().max().item()/127
                weights = (layer.weight/scale).round().clamp(-127, 127)
                layer.weight.copy_(weights*scale)
                layers.append(dict(s=scale, w=weights.to(torch.int8).flatten().tolist(),
                                   b=layer.bias.tolist()))
        error = (net(x)-y).abs().mean().item()*20
    stats = dict(parameters=sum(p.numel() for p in net.parameters()), frames=len(x),
                 train_mae_db=round(error, 3))
    if version == 3:
        stats.update(shape["counts"])
    print(stats)
    (work / f"{name}-metrics.json").write_text(json.dumps(stats, allow_nan=False))
    (work / f"{name}.json").write_text(json.dumps(dict(version=version, layers=layers),
                                                separators=(",", ":"), allow_nan=False))


def run(work, context=False):
    work.mkdir(parents=True, exist_ok=True)

    def command(*args):
        subprocess.run(args, check=True, cwd=HERE)

    flags = ["--context"] if context else []

    def render(stage):
        command("node", "trajectory.mjs", work, stage, *flags)

    def distill():
        for name in PINS:
            asset(work / "kokoro", name)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(command, sys.executable, "experiment.py", work, str(i))
                    for i in range(2)]
            for job in jobs:
                job.result()
        render("features")
        if context:
            with ThreadPoolExecutor(max_workers=2) as pool:
                baseline = pool.submit(command, sys.executable, "experiment.py", work, "--expanded")
                fit(work)
                baseline.result()
        else:
            fit(work)

    render("prepare")
    if context:
        distill()
        command("node", "compare.mjs", work)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            search = pool.submit(command, sys.executable, "search.py", work)
            distill()
            search.result()
    render("bench")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(command, sys.executable, "evaluate.py", work, engine, *flags)
                for engine in ("ctc", "whisper")]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    if sys.argv[2:] == ["--expanded"]:
        fit(work, expanded=True)
    elif sys.argv[2:] in (["0"], ["1"]):
        labels(work, int(sys.argv[2]))
    elif sys.argv[2:] in ([], ["--context"]):
        run(work, context=bool(sys.argv[2:]))
    else:
        sys.exit("Expected an output directory and optional --context")
