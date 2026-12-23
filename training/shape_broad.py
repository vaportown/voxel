"""Adapt the retained dynamic model to frame energy and broad vowel shape."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import contacts, lab_fit, phase_conv, phase_fit, shape_train, student, tournament as t
else:
    import contacts, lab_fit, phase_conv, phase_fit, shape_train, student, tournament as t

EPOCHS = 6
SEED = 8247
PITCH = 175


def parent(work):
    expected = t.load(t.HERE, "shape-shortlist")["sha256"]["dynamic"]
    data = (work / "out/dynamic.json").read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Wrong retained dynamic model")
    return json.loads(data), expected


def analysis():
    import torch
    step = math.log1p(10000 / 700) / 39
    hz = 700 * (torch.arange(40) * step).expm1()
    # Match the triangular filter normalization of trajectory.mjs. The
    # stored energies are means per band, so wide bands cover more bins.
    bins = torch.zeros(40)
    for k in range(1 + 10000 * 1024 // 24000):
        u = math.log1p(k * 24000 / 1024 / 700) / step
        j = int(u)
        bins[j] += 1 - (u - j)
        bins[j + 1] += u - j
    # At low frequencies flatten ripple at the approximate harmonic
    # spacing. Higher up, the analysis bands already span several bins.
    sigma = PITCH * (.32 + .28 * (-hz / 1400).exp())
    distance = (hz[:, None] - hz[None, :]) / sigma
    kernel = (-.5 * distance.square()).exp() * bins[:, None]
    kernel /= kernel.sum(0, keepdim=True)
    emphasis = .25 + ((hz >= 250) & (hz <= 3600)).float()
    return bins, kernel, emphasis / emphasis.mean()


def decompose(frames, bank):
    """Separate normalized broad shape and frame level in units of 20 dB."""
    bins, kernel, _ = bank
    power = (2 * math.log(10) * frames.clamp(-2.5, 3)).exp()
    level = .5 * (power @ bins).log10()
    return .5 * (power @ kernel).log10() - level[:, None], level


def objective(predicted, target, ids, kind, bank):
    import torch
    import torch.nn.functional as fn
    shape, level = decompose(predicted, bank)
    goal, energy = decompose(target, bank)
    shape_loss = fn.smooth_l1_loss(shape, goal, beta=.1, reduction="none")
    level_loss = fn.smooth_l1_loss(level, energy, beta=.08, reduction="none")
    point = fn.smooth_l1_loss(predicted, target, beta=.12, reduction="none").mean(1)
    # Favor the broad shape in stable vowels. Keep all bands and burst
    # levels supervised on both sides of every consonant boundary.
    focus = predicted.new_tensor([1., .6, .2, .15, .15])[kind]
    weight = predicted.new_tensor([.45, 1., 1.2, 1.15, 1.7])[kind]
    loss = (focus * (shape_loss * bank[2]).mean(1) + .60 * level_loss + weight * point).mean()
    linked = ids[1:] == ids[:-1]
    edges = torch.maximum(weight[1:], weight[:-1])
    detail = shape_train.detail(predicted.diff(dim=0), target.diff(dim=0))
    return loss + .5 * (detail * edges * linked).sum() / linked.sum().clamp_min(1)


def fit(work):
    saved, digest = parent(work)
    shape_train.verify(work)
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cache = work / "cache"
    bank = analysis()
    profile = t.load(work / "prior", "w12")
    frozen = student.network(dict(profile, version=2, inputs=376)).requires_grad_(False)
    net = shape_train.restore(saved)
    x, target, kind, linked = contacts.rows(cache, t.load(cache, "dimensions"), "train")
    base = frozen(x).clamp(-2.5, 3)
    features = phase_fit.context(x, base, linked)
    ids = phase_conv.runs(linked)
    del x
    opt = torch.optim.AdamW(net.parameters(), lr=.00035)
    for epoch in range(EPOCHS):
        if epoch == 4:
            opt.param_groups[0]["lr"] = .0001
        for i in phase_conv.batches(ids, budget=1024):
            opt.zero_grad(set_to_none=True)
            predicted = base[i] + net(features.index_select(0, i))
            loss = objective(predicted, target[i], ids[i], kind[i], bank)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
            opt.step()
        print("Finished broad epoch", epoch + 1, flush=True)

    # Report once after training on the same 32 ordinary probes as dynamic.
    x, db, linked = lab_fit.ordinary(cache)
    baseline = frozen(x).clamp(-2.5, 3)
    probe = phase_fit.context(x, baseline, linked)
    goal, level = decompose((db + 60) / 20, bank)

    @torch.no_grad()
    def metrics(network):
        y = (baseline + network(probe)).clamp(-2.5, 3)
        envelope, energy = decompose(y, bank)
        return dict(maeDb=(20 * y - 60 - db).abs().mean().item(),
                    shapeDb=20 * (envelope - goal).abs().mean().item(),
                    levelDb=20 * (energy - level).abs().mean().item())

    before, after = metrics(shape_train.restore(saved)), metrics(net)
    result = phase_fit.serialize(net)
    result.update(frames=len(features), validation=len(probe), seed=SEED, epochs=EPOCHS,
                  initialSha256=digest, approximateHz=PITCH, before=before["maeDb"],
                  after=after["maeDb"], diagnostics={"before": before, "after": after})
    (work / "out/broad-net.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    print("Development errors in dB before and after fine-tuning", before, after)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
