"""Refine the retained context weights using local spectral peaks and transitions."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

if __package__:
    from . import contacts, lab_fit, phase, phase_conv, phase_fit, student, tournament as t
else:
    import contacts, lab_fit, phase, phase_conv, phase_fit, student, tournament as t

SEED = 7307
EPOCHS = 8
# contour.mjs packs five 40-channel phone vectors followed by timing,
# burst and voicing. This is the planned drive, not measured teacher F0.
VOICE = 5 * 40 + 6


def verify(work):
    pins = {"prior/w12.json": phase.PARENTS["prior/w12.json"],
            "out/context-net.json": phase.CONTEXT}
    for name in ("dimensions.json", "train.f32", "probe.f32"):
        pins["cache/" + name] = t.PINS[name]
    for name, expected in pins.items():
        with (work / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Mismatched acoustic training input " + name)


def restore(saved):
    import torch
    if saved["lags"] != phase_fit.LAGS:
        raise ValueError("Unexpected context lags")
    net = phase_fit.model()
    with torch.no_grad():
        for layer, values in zip(net[::2], saved["layers"], strict=True):
            layer.weight.copy_(torch.tensor(values["w"]).reshape_as(layer.weight))
            layer.bias.copy_(torch.tensor(values["b"]))
    return net


def detail(predicted, target):
    """Penalize flattening signed changes more than equally large overshoots."""
    import torch.nn.functional as fn
    error = predicted - target
    # The targets are in units of 20 dB. A change of 8 dB or more gets
    # the maximum directional penalty. Flat regions have no preferred sign.
    shortfall = (-error * (target / .4).clamp(-1, 1)).relu()
    return (fn.smooth_l1_loss(predicted, target, beta=.08, reduction="none")
            + 1.6 * shortfall).mean(1)


def objective(predicted, target, ids, kind, voiced):
    import torch
    import torch.nn.functional as fn
    # Keep the absolute envelope anchored across the full inventory.
    weights = predicted.new_tensor([1., 1.3, 1.45, 1.4, 2.])[kind]
    point = fn.smooth_l1_loss(predicted, target, beta=.12, reduction="none").mean(1)

    def peaks(x):
        return x[:, 2:-2] - .5 * (x[:, :-4] + x[:, 4:])

    # Measure peaks on the reconstructed log spectrum. Taking differences
    # of only the neural residual would miss extrema carried by w12.
    bands = detail(peaks(predicted), peaks(target))
    loss = (weights * (point + .46 * bands)).mean()
    for lag, amount in ((1, .30), (3, .24)):
        same = ids[lag:] == ids[:-lag]
        switch = voiced[lag:] != voiced[:-lag]
        edges = torch.maximum(weights[lag:], weights[:-lag]) * (1 + 1.5 * switch)
        motion = detail(predicted[lag:] - predicted[:-lag], target[lag:] - target[:-lag])
        loss = loss + amount * (edges * motion * same).sum() / same.sum().clamp_min(1)
    return loss


def fit(work):
    verify(work)
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cache, out = work / "cache", work / "out"
    profile = t.load(work / "prior", "w12")
    frozen = student.network(dict(profile, version=2, inputs=376)).requires_grad_(False)
    initial = t.load(out, "context-net")
    net = restore(initial)
    x, target, kind, linked = contacts.rows(cache, t.load(cache, "dimensions"), "train")
    base = frozen(x).clamp(-2.5, 3)
    features = phase_fit.context(x, base, linked)
    voiced = x[:, VOICE] > 0
    ids = phase_conv.runs(linked)
    del x
    opt = torch.optim.AdamW(net.parameters(), lr=.00055)
    for epoch in range(EPOCHS):
        if epoch == 6:
            opt.param_groups[0]["lr"] = .00015
        for i in phase_conv.batches(ids, budget=1024):
            opt.zero_grad(set_to_none=True)
            predicted = base[i] + net(features.index_select(0, i))
            loss = objective(predicted, target[i], ids[i], kind[i], voiced[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
            opt.step()
        print("Finished detail epoch", epoch + 1, flush=True)

    # Only evaluate on the ordinary probe frames after the fixed schedule.
    net.eval().requires_grad_(False)
    x, db, linked = lab_fit.ordinary(cache)
    baseline = frozen(x).clamp(-2.5, 3)
    probe = phase_fit.context(x, baseline, linked)

    def mae(network):
        y = (baseline + network(probe)).clamp(-2.5, 3)
        return (20 * y - 60 - db).abs().mean().item()

    result = phase_fit.serialize(net)
    result.update(frames=len(features), validation=len(probe), seed=SEED, epochs=EPOCHS,
                  initialSha256=phase.CONTEXT, before=mae(restore(initial).requires_grad_(False)),
                  after=mae(net))
    (out / "dynamic.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    print("Development MAE in dB before and after fine-tuning", result["before"], result["after"])


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
