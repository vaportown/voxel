"""Learn amplitudes through a harmonic and noise power model. No waveform labels."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

if __package__:
    from . import contacts, lab_fit, student, tournament, transfer
else:
    import contacts, lab_fit, student, tournament, transfer

HARMONICS = 12
NOISE = [(350, 300), (1150, 650), (2600, 1250), (4900, 2000), (8000, 2700)]


def settings():
    out = {}
    for i, (mix, level, phase) in enumerate(product((.35, .8), (0, -8), (0, 1))):
        out[f"e{i}"] = dict(family="excitation", mix=mix, harmonicDb=level, phase=phase)
    for i, (mix, amount) in enumerate(product((0, .6), (.35, .7, 1, 1.35))):
        out[f"d{i}"] = dict(family="differentiable", mix=mix, amount=amount)
    for i, (steps, amount) in enumerate(product((1, 3), (.25, .5, .75, 1))):
        out[f"s{i}"] = dict(family="spectrum", mix=0, steps=steps, amount=amount)
    return out


def db(power):
    return 10 * power.clamp_min(1e-12).log10()


def bank():
    """Expected bin power per unit amplitude, averaging unknown absolute phase."""
    import torch
    window, analysis, interp = (x.float() for x in transfer._filters())
    # The training cache has neither F0 nor phase. Specify the nominal pitch
    # here and lock every harmonic to the actual Singer phase at rendering.
    t = torch.arange(720) / 24000
    phi = 2 * math.pi * 175 * torch.arange(1, HARMONICS + 1)[:, None] * t

    def power(signal):
        return torch.fft.rfft(window * signal, n=1024).abs().square()

    tones = (power(phi.sin()) + power(phi.cos())) / 2
    z = torch.exp(-2j * math.pi * torch.arange(513) / 1024)
    filters, noise = [], []
    for center, width in NOISE:
        r = math.exp(-math.pi * width / 24000)
        b, c = 2 * r * math.cos(2 * math.pi * center / 24000), r*r
        # A unit-variance independent white stream per resonator. Normalize
        # its stationary output to unit variance before the amplitude gain.
        response = (1 - b*z + c*z*z).abs().reciprocal().square()
        gain = float(response.mean().rsqrt())
        filters.append([gain, b, c])
        noise.append(response * gain**2 * window.square().sum())
    bins = torch.cat((tones, torch.stack(noise)))
    return bins, analysis, interp, filters


def amplitudes(net, features, base, basis):
    level, anchor = basis.max(1)
    offset = base[:, anchor] - db(level)
    gain = offset - 5 + 19 * net(features).tanh()
    return gain.clamp(-100, -14)


def reconstruct(net, correct, features, base, basis):
    gains = amplitudes(net, features, base, basis)
    spectrum = db(10 ** (gains / 10) @ basis)
    # Learn a bounded residual from the filterbank mismatch and the two
    # sides of the current contact. Both losses flow through the amplitudes.
    import torch
    cues = torch.cat(((spectrum - base) / 20, features[:, 40:]), dim=1)
    correction = 8 * correct(cues).tanh()
    return gains, spectrum, correction


def compensate(base, leakage, steps, amount):
    """Invert the blur from linear interpolation through overlapping mel bands."""
    trial = base
    for _ in range(steps):
        mismatch = base - db(10 ** (trial / 10) @ leakage)
        trial = base + (trial - base + mismatch).clamp(-6, 6)
    return base + amount * (trial - base)


def loss(config, base, target, gains, correction, bins, analysis, interp, leakage):
    # Approximate the physical carrier by interpolating its predicted power.
    # Ignore phase cross-terms and overlap-add. Phase-only pairs intentionally
    # tie here. The waveform evaluation measures their actual differences.
    goal = base
    if config["family"] == "spectrum":
        goal = compensate(base, leakage, config["steps"], config["amount"])
    elif config["family"] == "differentiable":
        goal = base + config["amount"] * correction
    goal = goal.clamp(-110, 0)
    power = (10 ** ((base - db(analysis.sum(0))) / 10)) @ interp
    mix = config["mix"]
    if mix:
        gain = gains.clone()
        gain[:, :HARMONICS] += config.get("harmonicDb", 0)
        power = (1 - mix)**2 * power + mix**2 * (10 ** (gain / 10) @ bins)
    for i in range(3):
        diff = goal - db(power @ analysis)
        delta = diff.clamp(-6, 6) if i else diff.clamp(-120, 60)
        power = power * 10 ** ((delta @ interp) / 10)
    return (db(power @ analysis) - target).abs().mean().item()


def fit(work):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(354)
    cache = work / "cache"
    out = work / "out"
    tournament.check(cache)
    out.mkdir(exist_ok=True)
    shape = json.loads((cache / "dimensions.json").read_bytes())
    profile = json.loads((cache / "adapted.json").read_bytes())
    if (shape["train"]["rows"], shape["train"]["frames"], shape["inputs"],
            shape["outputs"], profile["version"]) != (775, 121727, 376, 40, 4):
        raise ValueError("Expected pinned connected phrase features")
    frozen = student.network(dict(profile, version=2, inputs=376)).requires_grad_(False)

    def inputs(x):
        base = (20 * frozen(x) - 60).clamp(-110, 0)
        return torch.cat(((base + 60) / 20, x[:, 312:332]), dim=1), base

    bins, analysis, interp, filters = bank()
    basis = bins @ analysis
    x, y, _, _ = contacts.rows(cache, shape, "train")
    features, base = inputs(x)
    del x
    target = 20 * y - 60
    net = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Linear(32, len(bins)))
    correct = nn.Linear(60, 40)
    optimizer = torch.optim.AdamW([*net.parameters(), *correct.parameters()], lr=.004)
    for _ in range(8):
        for j in torch.randperm(len(y)).split(1024):
            _, predicted, delta = reconstruct(net, correct, features[j], base[j], basis)
            direct = predicted - target[j]
            refined = base[j] + delta - target[j]
            cost = (.25 * direct.abs() + refined.abs() + .01 * refined.square()).mean()
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            optimizer.step()

    def layer(m):
        return dict(w=m.weight.tolist(), b=m.bias.tolist())

    with torch.no_grad():
        x, target, _ = lab_fit.ordinary(cache)
        features, base = inputs(x)
        gains, _, correction = reconstruct(net, correct, features, base, basis)
        leakage = interp @ (analysis / analysis.sum(0))
        configs = settings()
        for config in configs.values():
            config["loss"] = loss(config, base, target, gains, correction,
                                  bins, analysis, interp, leakage)
        model = dict(layers=[layer(m) for m in (net[0], net[2], correct)],
                     filters=filters, basis=basis.tolist(), harmonics=HARMONICS,
                     leakage=leakage.tolist(), developmentRows=32)
        for name, payload in (("source", model), ("sources", configs)):
            (out / (name + ".json")).write_text(json.dumps(payload, allow_nan=False))
    print("Source settings", len(configs), "training frames", len(y), "development frames", len(x))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    fit(parser.parse_args().work)
