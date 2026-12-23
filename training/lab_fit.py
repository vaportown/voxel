"""Learn residuals on the frozen phrase model and rank acoustic variants."""
import argparse
from itertools import product
import json
from pathlib import Path

if __package__:
    from . import contacts, student, tournament
else:
    import contacts, student, tournament


def variants():
    configs = {}
    gains = (0.55, 0.85, 1.1, 1.4)

    def add(family, gain, *, mix=0, tilt=0, lag=3, bias=0):
        key = family[0] + f"{len(configs) % 32:02}"
        configs[key] = dict(family=family, gain=gain, mix=mix, tilt=tilt, lag=lag, bias=bias)

    for tilt, gain in product((-.6, -.4, -.2, 0, .15, .3, .45, .6), gains):
        add("residual", gain, tilt=tilt)
    for lag, bias, gain in product((1, 2, 4, 6), (-.5, .5), gains):
        add("context", gain, mix=.5, lag=lag, bias=bias)
    for mix, gain in product((-.75, -.4, .25, .5, .75, 1., 1.4, 1.75), gains):
        add("weights", gain, mix=mix)
    return configs


def ordinary(cache):
    """Use only the final 32 ordinary sentences in the pinned probe layout."""
    import numpy as np
    import torch
    width = 376 + 43
    with (cache / "probe.f32").open("rb") as stream:
        stream.seek(-5402 * width * 4, 2)
        data = torch.from_numpy(np.fromfile(stream, dtype="<f4").reshape(5402, width))
    ids = data[:, -2]
    if not torch.equal(torch.unique_consecutive(ids), torch.arange(833, 865)):
        raise ValueError("Expected the 32 ordinary development sentences")
    linked = (ids[1:] == ids[:-1]) & (data[1:, -1] == data[:-1, -1] + 1)
    return data[:, :376], data[:, 376:416].clamp(-105, 0), linked


def context(base, x, linked, lag=3, bias=0):
    """Clamp at gaps and sentence boundaries, as in lab-predict.mjs."""
    import torch
    index = torch.arange(len(x))
    left, right = index, index
    for _ in range(lag):
        left = torch.cat((left[:1], torch.where(linked, left[:-1], index[1:])))
        right = torch.cat((torch.where(linked, right[1:], index[:-1]), right[-1:]))
    return torch.cat((base, x[:, -64:], (base[left] - base) * (1 - bias),
                      (base[right] - base) * (1 + bias)), dim=1)


def train(base, x, y, kind, linked):
    import torch
    torch.manual_seed(1729)
    net = torch.nn.Sequential(torch.nn.Linear(184, 48), torch.nn.SiLU(), torch.nn.Linear(48, 80))
    inputs = context(base, x, linked)
    target = y - base
    # Share a hidden representation. The first head sees uniform examples,
    # the second emphasizes consonants, vowel edges, and especially releases.
    focus = torch.tensor([1., 3., 3., 5., 9.])[kind]
    focus /= focus.mean()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    for epoch in range(16):
        if epoch == 12:
            optimizer.param_groups[0]["lr"] = .0007
        for ix in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            pred = net(inputs[ix]).view(-1, 2, 40)
            truth = target[ix, None, :].expand_as(pred)
            error = torch.nn.functional.smooth_l1_loss(pred, truth, beta=.15, reduction="none")
            loss = (error[:, 0] + error[:, 1] * focus[ix, None]).mean()
            loss.backward()
            optimizer.step()
    return net.eval().requires_grad_(False)


def serialize(net):
    return dict(layers=[dict(w=l.weight.flatten().tolist(), b=l.bias.tolist())
                        for l in (net[0], net[2])])


def corrected(base, heads, config):
    """Interpolate the affine heads on shared hidden units, including bias."""
    import torch
    a, b = heads.chunk(2, dim=1)
    delta = a + config["mix"] * (b - a)
    gain = config["gain"] * (1 + config["tilt"] * torch.linspace(-1, 1, 40))
    return (base * 20 - 60 + (20 * gain * delta).clamp(-12, 12)).clamp(-110, 0)


def fit(work):
    import torch
    torch.set_num_threads(1)
    cache, out = work / "cache", work / "out"
    tournament.check(cache)
    shape = tournament.load(cache, "dimensions")
    profile = tournament.load(cache, "adapted")
    if shape["train"]["rows"] != 775 or shape["inputs"] != 376 or profile["version"] != 4:
        raise ValueError("Expected the frozen phrase model")
    frozen = student.network(dict(profile, version=2, inputs=376)).requires_grad_(False)
    x, y, kind, linked = contacts.rows(cache, shape, "train")
    net = train(frozen(x).clamp(-2.5, 3), x, y, kind, linked)
    del x, y, kind, linked
    x, db, linked = ordinary(cache)
    base = frozen(x).clamp(-2.5, 3)
    model = serialize(net)
    model.update(trainRows=775, devRows=32, devFrames=len(x),
                 baseLoss=(base * 20 - 60 - db).abs().mean().item())
    configs = variants()
    predictions = {}
    for config in configs.values():
        key = config["lag"], config["bias"]
        if key not in predictions:
            predictions[key] = net(context(base, x, linked, *key))
        prediction = corrected(base, predictions[key], config)
        config["loss"] = (prediction - db).abs().mean().item()
    out.mkdir(exist_ok=True)
    for name, data in (("residual", model), ("variants", configs)):
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    fit(parser.parse_args().work)
