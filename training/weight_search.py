"""Fit 16 output projections from the same frozen Contacts hidden activations."""
import argparse
from itertools import product
import json
from pathlib import Path

if __package__:
    from . import contacts, student
else:
    import contacts, student


# Training inputs from run 51241943559. The saved phrase projection is
# a comparison condition only. Leave the probe file unopened.
PINS = {
    "initial.json": "09020ccde75181b22f3aad981e1c466e3d4bb511ee710917206514215a4c3419",
    "train.f32": "f219780760b4164ed62fc3914b1b86ec541df4eb0260f20e7b6618f168efb0ef",
    "adapted.json": "47268c8aed4fa401677cc0a49b82c8ca7a7edcd3b4ff524e21ca83e0235c7b8c",
}
# Vowels, vowel edges, other consonants, stop closures, stop releases.
WEIGHTS = {
    "uniform": (1, 1, 1, 1, 1),
    "balanced": (1, 1.35, 1.2, 1.25, 1.8),
    "boundaries": (1, 3, 1.5, 1.5, 4),
    "stops": (1, 1.5, 1.5, 3, 8),
}


def equations(base, x, y, kind, adjacent):
    """Cache [HᵀH | HᵀR] for each class and its incoming transitions."""
    import torch
    hidden = base[:-1](x)
    residual = y - base[-1](hidden)
    data = torch.cat((hidden, hidden.new_ones((len(x), 1)), residual), dim=1).double()
    width = hidden.shape[1] + 1

    def cross(rows):
        return rows[:, :width].T @ rows

    terms = []
    for i in range(len(contacts.GROUPS)):
        mask = kind == i
        # contacts.rows excludes sentence boundaries and gaps in the frame grid.
        j, = torch.where(mask[1:] & adjacent)
        terms.append((cross(data[mask]), cross(data[j + 1] - data[j])))
    return terms


def solve(terms, weights, derivative, regularization):
    import torch
    system = sum(w * (point + derivative * change)
                 for w, (point, change) in zip(weights, terms, strict=True))
    width = system.shape[0]
    gram = system[:, :width]
    # The constant column sums frame weights. Its first difference is zero.
    penalty = regularization * gram[-1, -1].item()
    gram.diagonal().add_(penalty)
    delta = torch.linalg.solve(gram, system[:, width:]).float()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite projection update")
    return delta


def quantize(layer, delta):
    """Match ridge.projection's signed weight codes and floating-point bias."""
    import torch
    weight = layer.weight + delta[:-1].T
    bias = layer.bias + delta[-1]
    scale = weight.abs().max().item() / 127 or 1.
    codes = (weight / scale).round().clamp(-127, 127).to(torch.int8)
    return dict(s=scale, w=codes.flatten().tolist(), b=bias.tolist())


def fit(cache, output):
    from hashlib import file_digest
    import torch
    torch.set_num_threads(1)
    for name, expected in PINS.items():
        with (cache / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected phrase cache file {name}")
    shape = json.loads((cache / "dimensions.json").read_bytes())
    initial = json.loads((cache / "initial.json").read_bytes())
    if (shape["train"]["rows"], shape["train"]["frames"], shape["inputs"],
            shape["outputs"], initial["version"]) != (775, 121727, 376, 40, 4):
        raise ValueError("Expected the connected phrase training features")
    base = student.network(dict(initial, inputs=shape["inputs"], version=2)).requires_grad_(False)
    x, y, kind, adjacent = contacts.rows(cache, shape, "train")
    terms = equations(base, x, y, kind, adjacent)
    exposure = dict(rows=shape["train"]["rows"], frames=len(x), adjacentPairs=int(adjacent.sum()))
    configs = {}
    # The saved phrase fit used uniform weights, zero derivative, and 0.05.
    for index, (scheme, derivative, reg) in enumerate(product(WEIGHTS, (0, 1), (0.005, 0.15))):
        key = f"w{index:02d}"
        weights = WEIGHTS[scheme]
        delta = solve(terms, weights, derivative, reg)
        profile = dict(version=4, layers=[*initial["layers"][:-1], quantize(base[-1], delta)])
        (output / f"{key}.json").write_text(json.dumps(profile, allow_nan=False, separators=(",", ":")))
        configs[key] = dict(scheme=scheme, classWeights=dict(zip(contacts.GROUPS, weights, strict=True)),
                            derivative=derivative, regularization=reg, exposure=exposure)
    (output / "weights.json").write_text(json.dumps(configs, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit(args.cache, args.output)
