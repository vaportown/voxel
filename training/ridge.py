"""Fit a single residual projection on the frozen Contacts hidden features."""
import argparse
import json
from pathlib import Path
from time import perf_counter

if __package__:
    from . import contacts, replay, student
else:
    import contacts, replay, student


def projection(base, x, y, penalty):
    import torch
    hidden = base[:-1](x)
    residual = (y - base[-1](hidden)).double()
    # The appended constant gives bias changes the same penalty as weights.
    design = torch.cat((hidden, hidden.new_ones((len(x), 1))), dim=1).double()
    gram = design.T @ design
    gram.diagonal().add_(penalty)
    delta = torch.linalg.solve(gram, design.T @ residual).float()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite projection update")
    # Quantize only the fitted layer to keep the original hidden scales intact.
    weight = base[-1].weight + delta[:-1].T
    bias = base[-1].bias + delta[-1]
    scale = weight.abs().max().item() / 127 or 1.
    codes = (weight / scale).round().clamp(-127, 127).to(torch.int8)
    return dict(s=scale, w=codes.flatten().tolist(), b=bias.tolist())


def fit(work, previous=None):
    shape = json.loads((work / "dimensions.json").read_text())
    pilot = replay.reference(shape, previous)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    initial = json.loads((work / "initial.json").read_text())
    drills = shape["drillProbes"]
    if (initial["version"] != 4 or shape["outputs"] != 40 or drills <= 0
            or shape["probe"]["rows"] != drills + 32):
        raise ValueError("Expected Contacts with drill probes and 32 ordinary probes")

    def load(profile):
        # Contacts uses the same three linear layers and SiLU as the v2 loader.
        manifest = dict(profile, version=2, inputs=shape["inputs"])
        return student.network(manifest).requires_grad_(False)

    base = load(initial)
    x, y, *_ = contacts.rows(work, shape, "train")
    penalty = 0.05 * len(x)
    start = perf_counter()
    layer = projection(base, x, y, penalty)
    elapsed = perf_counter() - start
    adapted = dict(version=4, layers=[*initial["layers"][:-1], layer])
    payload = json.dumps(adapted, allow_nan=False, separators=(",", ":")).encode()
    candidate = load(adapted)
    # The previous fit is only a reference. Center the solve on the same
    # initial model so the replayed examples enter exactly once.
    reference = load(pilot) if pilot is not None else base

    # Use the same per-frame 40-band MAE as contacts.acoustic. A probe
    # subset can lack an entire consonant group, so report only the mean.
    def score(inputs, targets):
        def mae(model):
            errors = (model(inputs) - targets).abs().mean(1) * 20
            return round(errors.mean().item(), 4)
        return dict(before=mae(reference), after=mae(candidate))

    px, py, *_ = contacts.rows(work, shape, "probe")
    ids = np.memmap(work / "probe.f32", dtype="<f4", mode="r").reshape(
        -1, shape["inputs"] + 43)[:, -2]
    # rows() validates consecutive global sentence IDs. Each spans a
    # variable number of frames, even for the short pronunciation drills.
    cut = int(np.searchsorted(ids, shape["train"]["rows"] + drills))
    report = dict(shape=shape, penalty=penalty, fitSeconds=elapsed, bytes=len(payload),
                  parameters=sum(p.numel() for p in base.parameters()),
                  updatedParameters=sum(p.numel() for p in base[-1].parameters()),
                  train=score(x, y), probe=score(px, py),
                  drills=score(px[:cut], py[:cut]), ordinary=score(px[cut:], py[cut:]))
    if "freshDrillProbes" in shape:
        end = shape["train"]["rows"] + shape["freshDrillProbes"]
        split = int(np.searchsorted(ids, end))
        if not 0 < split < cut:
            raise ValueError("Expected both fresh and cached drill probes")
        report["fresh"] = score(px[:split], py[:split])
        report["cached"] = score(px[split:cut], py[split:cut])
        report["freshRows"] = []
        for i in range(shape["train"]["rows"], end):
            a, b = np.searchsorted(ids, [i, i + 1])
            report["freshRows"].append(dict(frames=int(b - a), **score(px[a:b], py[a:b])))
    metrics = json.dumps(report, allow_nan=False, indent=2)
    (work / "adapted.json").write_bytes(payload)
    (work / "ridge.json").write_text(metrics)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(args.work, args.previous), allow_nan=False))
