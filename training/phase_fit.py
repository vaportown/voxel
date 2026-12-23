"""Predict correlated changes in the vocal tract across several phone lengths."""
import json
from pathlib import Path
import sys

if __package__:
    from . import contacts, lab_fit, student, tournament as t
else:
    import contacts, lab_fit, student, tournament as t

LAGS = [2, 6, 12]
WIDTH = 376 + 40 * (1 + 2 * len(LAGS))


def context(x, base, linked):
    import torch
    index = torch.arange(len(x))
    left = right = index
    views = [x, base]
    for step in range(1, max(LAGS) + 1):
        left = torch.cat((left[:1], torch.where(linked, left[:-1], index[1:])))
        right = torch.cat((torch.where(linked, right[1:], index[:-1]), right[-1:]))
        if step in LAGS:
            views.extend([base[left] - base, base[right] - base])
    return torch.cat(views, dim=1)


def model():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(WIDTH, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 40))


def serialize(net):
    return dict(lags=LAGS, layers=[dict(w=l.weight.flatten().tolist(), b=l.bias.tolist()) for l in net[::2]])


def fit(work):
    import torch
    import torch.nn.functional as fn
    torch.manual_seed(581)
    torch.set_num_threads(2)
    cache = work / "cache"
    profile = t.load(work / "prior", "w12")
    frozen = student.network(dict(profile, version=2, inputs=376)).requires_grad_(False)
    x, y, kind, linked = contacts.rows(cache, t.load(cache, "dimensions"), "train")
    base = frozen(x).clamp(-2.5, 3)
    features = context(x, base, linked)
    target = y - base
    weight = torch.tensor([1., 1.4, 1.5, 1.25, 2.])[kind]
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    # Train on contiguous groups to supervise local spectral motion. Mask
    # boundaries and rests even inside a group. Reshuffle groups each epoch.
    groups = torch.arange(len(x) // 16 * 16).reshape(-1, 16)
    for epoch in range(24):
        if epoch == 18:
            opt.param_groups[0]["lr"] = .0005
        for batch in groups[torch.randperm(len(groups))].split(64):
            i = batch.flatten()
            opt.zero_grad(set_to_none=True)
            pred = net(features[i])
            err = pred - target[i]
            loss = (fn.smooth_l1_loss(pred, target[i], beta=.12, reduction="none").mean(1) * weight[i]).mean()
            valid = (i[1:] == i[:-1]+1) & linked[i[1:]-1]
            # Supervise adjacent frames and spectral slopes, with a small
            # penalty for losing contrast across the formants.
            loss = loss + .4 * (err.diff(dim=0).abs().mean(1) * valid).mean() + .28 * err.diff(dim=1).abs().mean()
            loss.backward()
            opt.step()
        if epoch % 6 == 5:
            print("Finished epoch", epoch + 1, flush=True)
    net.requires_grad_(False)
    x, db, linked = lab_fit.ordinary(cache)
    before = frozen(x).clamp(-2.5, 3)
    delta = net(context(x, before, linked))
    result = serialize(net)
    result.update(frames=len(groups)*16, validation=len(x), seed=581,
                  before=(20*before - 60 - db).abs().mean().item(),
                  after=(20*(before+delta).clamp(-2.5, 3) - 60 - db).abs().mean().item())
    (work / "out/context-net.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    print("Development MAE in dB", result["before"], result["after"])


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
