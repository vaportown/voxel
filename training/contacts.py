"""Fit a spectrum model with consonant contacts and token-aligned supervision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import benchmark96, experiment, pack_comparison, recognize, student, teacher, whisper_check
else:
    import benchmark96, experiment, pack_comparison, recognize, student, teacher, whisper_check

HERE = Path(__file__).resolve().parent
GROUPS = ("vowel", "vowel_edge", "other_consonant", "closure", "burst")


def expand(base, inputs):
    """Preserve the installed predictions until the first acoustic update."""
    import torch
    nn = torch.nn
    net = nn.Sequential(nn.Linear(inputs, 112), nn.SiLU(), nn.Linear(112, 96),
                        nn.SiLU(), nn.Linear(96, 40))
    with torch.no_grad():
        for old, new in zip(base[::2], net[::2]):
            # Additional units have random inputs but zero outgoing weights.
            new.weight[:old.out_features].zero_()
            new.weight[:old.out_features, :old.in_features].copy_(old.weight)
            new.bias[:old.out_features].copy_(old.bias)
    return net


def quantize(model):
    import torch
    net = deepcopy(model)
    layers = []
    with torch.no_grad():
        for layer in net[::2]:
            scale = layer.weight.abs().max().item() / 127
            w = (layer.weight/scale).round().clamp(-127, 127)
            layer.weight.copy_(w*scale)
            layers.append(dict(s=scale, w=w.to(torch.int8).flatten().tolist(), b=layer.bias.tolist()))
    return net, dict(version=4, layers=layers)


def rows(work, shape, split):
    import numpy as np
    import torch
    n = shape["inputs"]
    data = np.fromfile(work / (split+".f32"), dtype="<f4").reshape(-1, n+43)
    if not np.isfinite(data).all() or len(data) != shape[split]["frames"]:
        raise ValueError("Nonfinite or incomplete examples")
    data = torch.from_numpy(data)
    offset = 0 if split == "train" else shape["train"]["rows"]
    sentences = torch.arange(offset, offset + shape[split]["rows"])
    if not torch.equal(torch.unique_consecutive(data[:, -2]), sentences):
        raise ValueError("Missing, reordered, or misplaced training sentences")
    x = data[:, :n]
    y = (data[:, n:n+40].clamp(-105, 0) + 60)/20
    kind = data[:, -3].long()
    if kind.min() < 0 or kind.max() >= len(GROUPS):
        raise ValueError("Invalid acoustic frame group")
    # A change is defined only for consecutive frames within a single take.
    contiguous = ((data[1:, -2] == data[:-1, -2]) &
                  (data[1:, -1] == data[:-1, -1]+1))
    return x, y, kind, contiguous


def acoustic(model, data):
    import torch
    x, y, kind, _ = data
    with torch.no_grad():
        errors = (model(x[:, :model[0].in_features])-y).abs().mean(1)*20
    report = {}
    for name, mask in [("all", kind >= 0), ("consonants_and_edges", kind > 0),
                       *[(name, kind == k) for k, name in enumerate(GROUPS)]]:
        if not mask.any():
            raise ValueError("Missing probe frames for " + name)
        report[name] = dict(frames=int(mask.sum()), mae_db=round(errors[mask].mean().item(), 4))
    return report


def fit(work):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(731)
    shape = json.loads((work / "dimensions.json").read_text())
    if (shape["train"]["rows"] != 410 or shape["probe"]["rows"] != 32 or
            shape["inputs"] != shape["prefix"]+64 or shape["outputs"] != 40):
        raise ValueError("Unexpected training dimensions")
    initial = json.loads((work / "initial.json").read_text())
    base = student.network(dict(initial, inputs=shape["prefix"]))
    net = expand(base, shape["inputs"])
    x, y, kind, adjacent = rows(work, shape, "train")
    probe = rows(work, shape, "probe")
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0016)
    # A closure may last several frames. A release can occupy just one.
    weights = torch.tensor([1., 1.35, 1.20, 1.25, 1.80])[kind]
    for epoch in range(40):
        if epoch == 30:
            optimizer.param_groups[0]["lr"] *= .2
        for batch in torch.randperm(len(x)).split(512):
            optimizer.zero_grad(set_to_none=True)
            residual = net(x[batch]) - y[batch]
            point = (residual.square() + .18*residual.abs()).mean(1)
            loss = (point*weights[batch]).mean()
            # Supervise the direction and size of changes through adjacent
            # frames, avoiding gaps between utterances and pauses.
            valid = (batch > 0) & adjacent[batch-1] & (kind[batch] > 0)
            prev = batch[valid]-1
            if len(prev):
                delta = residual[valid] - (net(x[prev])-y[prev])
                loss = loss + .28 * delta.square().mean()
            loss.backward()
            optimizer.step()
        if (epoch+1) % 10 == 0:
            print("Acoustic epoch", epoch+1, flush=True)
    candidate, profile = quantize(net)
    report = dict(shape, parameters=sum(p.numel() for p in candidate.parameters()),
                  baseline=acoustic(base, probe), contacts=acoustic(candidate, probe))
    benchmark96.save(work / "contacts-metrics.json", report)
    (work / "contacts.json").write_text(json.dumps(profile, allow_nan=False, separators=(",", ":")))
    print(report, flush=True)


def command(*args):
    subprocess.run(args, cwd=HERE, check=True)


def parallel(*jobs):
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fn, *args) for fn, *args in jobs]
        for job in futures:
            job.result()


def generate(work):
    work.mkdir(parents=True, exist_ok=True)
    command("node", "contacts.mjs", work, "prepare")
    for name in teacher.PINS:
        teacher.asset(work / "kokoro", name)
    parallel((command, sys.executable, "benchmark96.py", work, "reference"),
             *((command, sys.executable, "contacts.py", work, "labels", str(i)) for i in range(3)))


def measure(work):
    def render_and_score(i):
        command("node", "contacts.mjs", work, "render", str(i))
        command(sys.executable, "benchmark96.py", work, "score", str(i))

    parallel(*[(render_and_score, i) for i in range(benchmark96.PARTS)])
    benchmark96.report(work)
    pack_comparison.pack_contacts(work)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("generate", "labels", "fit", "measure"))
    parser.add_argument("part", type=int, choices=range(3), nargs="?")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.stage == "generate":
        generate(work)
    elif args.stage == "labels":
        experiment.labels(work, args.part, 3, tokens=True)
    elif args.stage == "fit":
        command("node", "contacts.mjs", work, "features")
        parallel((fit, work), (recognize.assets, work / "recognizer"),
                 (whisper_check.assets, work / "whisper"))
    else:
        measure(work)
