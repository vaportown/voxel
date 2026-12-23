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
    phrases = shape.get("phraseProbes", 0)
    if (initial["version"] != 4 or shape["outputs"] != 40 or drills <= 0
            or shape["probe"]["rows"] != phrases + drills + 32):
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

    px, py, kinds, _ = contacts.rows(work, shape, "probe")
    ids = np.memmap(work / "probe.f32", dtype="<f4", mode="r").reshape(
        -1, shape["inputs"] + 43)[:, -2]
    # rows() validates consecutive global sentence IDs. Each spans a
    # variable number of frames, even for the short pronunciation drills.
    def bounds(start, stop):
        return np.searchsorted(ids, [shape["train"]["rows"] + i for i in (start, stop)])

    def group(start, stop):
        a, b = bounds(start, stop)
        if not 0 <= a < b <= len(ids):
            raise ValueError("Empty or misplaced acoustic probes")
        return score(px[a:b], py[a:b])

    count = phrases + drills
    report = dict(shape=shape, penalty=penalty, fitSeconds=elapsed, bytes=len(payload),
                  parameters=sum(p.numel() for p in base.parameters()),
                  updatedParameters=sum(p.numel() for p in base[-1].parameters()),
                  train=score(x, y), probe=score(px, py),
                  drills=group(phrases, count), ordinary=group(count, count + 32))
    if "freshDrillProbes" in shape:
        end = phrases + shape["freshDrillProbes"]
        if not phrases < end < count:
            raise ValueError("Expected both fresh and cached drill probes")
        report["fresh"] = group(phrases, end)
        report["cached"] = group(end, count)
        if phrases:
            report["phrases"] = group(0, phrases)
            a, b = bounds(0, phrases)
            report["phraseGroups"] = {}
            for k, name in enumerate(contacts.GROUPS):
                mask = kinds[a:b] == k
                if mask.any():
                    report["phraseGroups"][name] = dict(
                        frames=int(mask.sum()), **score(px[a:b][mask], py[a:b][mask]))
        rows = report["phraseRows" if phrases else "freshRows"] = []
        for i in range(phrases or end):
            a, b = bounds(i, i + 1)
            rows.append(dict(frames=int(b - a), **score(px[a:b], py[a:b])))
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
