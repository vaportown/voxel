"""Learn temporal residuals on the frozen w12 spectrum from cached contact frames."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import contacts, lab, lab_fit, student, tournament as t
else:
    import contacts, lab, lab_fit, student, tournament as t

DILATIONS = (1, 2, 4, 8, 1)
CHANNELS = 64
SEED = 7523
EPOCHS = 16


def runs(linked):
    """Distinct IDs at every sentence boundary and every missing frame."""
    import torch
    return torch.cat((torch.zeros(1, dtype=torch.long), (~linked).long().cumsum(0)))


def batches(ids, budget=2048):
    """Shuffle whole runs. Each frame appears once, including the final partial batch."""
    import torch
    spans = torch.arange(len(ids)).split(torch.bincount(ids).tolist())
    group, size, remaining = [], 0, len(ids)
    for i in torch.randperm(len(spans)).tolist():
        group.append(spans[i])
        size += len(spans[i])
        remaining -= len(spans[i])
        if size >= budget and remaining > budget // 2:
            yield torch.cat(group)
            group, size = [], 0
    if group:
        yield torch.cat(group)


def model():
    import torch.nn as nn
    return nn.ModuleList([
        nn.Linear(416, CHANNELS),
        *(nn.Linear(3 * CHANNELS, CHANNELS) for _ in DILATIONS),
        nn.Linear(CHANNELS, 40),
    ])


def taps(ids, dilation):
    """Three-tap kernels use a shared zero row outside the contiguous run."""
    import torch
    center = torch.arange(len(ids))
    pos = center[:, None] + torch.tensor([-dilation, 0, dilation])
    valid = (pos >= 0) & (pos < len(ids)) & (ids[pos.clamp(0, len(ids)-1)] == ids[:, None])
    return torch.where(valid, pos, len(ids)).flatten()


def predict(net, features, ids):
    import torch.nn.functional as fn
    gather = {d: taps(ids, d) for d in sorted(set(DILATIONS))}
    hidden = fn.silu(net[0](features))
    for i, dilation in enumerate(DILATIONS, start=1):
        # Lower the dilated convolution to one dense multiply per layer,
        # without padding every sentence to the length of its longest peer.
        padded = fn.pad(hidden, (0, 0, 0, 1))
        view = padded.index_select(0, gather[dilation]).view(len(ids), 3 * CHANNELS)
        hidden = hidden + fn.silu(net[i](view))
    return net[-1](hidden)


def objective(delta, target, ids, weight):
    import torch.nn.functional as fn
    err = delta - target
    point = fn.smooth_l1_loss(delta, target, beta=.13, reduction="none").mean(1)
    loss = (weight * point).mean()
    # Compare spectral motion over 10 and 40 ms. Never measure an edge
    # between runs, including adjacent items after shuffling.
    for lag, amount in ((1, .38), (4, .22)):
        same = ids[lag:] == ids[:-lag]
        change = (err[lag:] - err[:-lag]).abs().mean(1)
        loss = loss + amount * (change * same).sum() / same.sum().clamp_min(1)
    # Contrast of a band against the two flanks of a local spectral peak.
    contrast = err[:, 2:-2] - .5 * (err[:, 4:] + err[:, :-4])
    return loss + .24 * contrast.abs().mean()


def serialize(net):
    return dict(dilations=list(DILATIONS),
                layers=[dict(w=l.weight.flatten().tolist(), b=l.bias.tolist()) for l in net])


def fit(work):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    cache = work / "cache"
    t.check(cache)
    if sha256((work / "prior/w12.json").read_bytes()).hexdigest() != lab.INCUMBENT:
        raise ValueError("Expected the pinned w12 profile")
    profile = t.load(work / "prior", "w12")
    frozen = student.network(dict(profile, version=2, inputs=376)).requires_grad_(False)
    x, y, kind, linked = contacts.rows(cache, t.load(cache, "dimensions"), "train")
    base = frozen(x).clamp(-2.5, 3)
    features = torch.cat((x, base), dim=1)
    target = y - base
    ids = runs(linked)
    weight = torch.tensor([1., 1.4, 1.45, 1.25, 1.95])[kind]
    del x, y, base
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0023)
    for epoch in range(EPOCHS):
        if epoch == 12:
            optimizer.param_groups[0]["lr"] = .00055
        for i in batches(ids):
            optimizer.zero_grad(set_to_none=True)
            group = ids[i]
            delta = predict(net, features.index_select(0, i), group)
            loss = objective(delta, target[i], group, weight[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
            optimizer.step()
        if epoch % 4 == 3:
            print("Finished temporal epoch", epoch + 1, flush=True)

    # Report the ordinary development split once after the fixed schedule.
    net.eval().requires_grad_(False)
    x, db, linked = lab_fit.ordinary(cache)
    base = frozen(x).clamp(-2.5, 3)
    after = (base + predict(net, torch.cat((x, base), dim=1), runs(linked))).clamp(-2.5, 3)
    result = serialize(net)
    result.update(seed=SEED, epochs=EPOCHS, frames=len(features), validation=len(x),
                  parameters=sum(p.numel() for p in net.parameters()),
                  before=(20 * base - 60 - db).abs().mean().item(),
                  after=(20 * after - 60 - db).abs().mean().item())
    out = work / "out"
    out.mkdir(exist_ok=True)
    (out / "dilated.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    print("Development MAE in dB", result["before"], result["after"])


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
