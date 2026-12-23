"""Predict corrections to w12 with one bidirectional GRU over each continuous phrase."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

if __package__:
    from . import contacts, lab, lab_fit, phase_fit, student, tournament
else:
    import contacts, lab, lab_fit, phase_fit, student, tournament

SEED, EPOCHS, BATCH = 613, 10, 20
ENCODED, HIDDEN, HEAD = 80, 48, 80


def model():
    from torch import nn
    return nn.ModuleDict({
        "encoder": nn.Linear(phase_fit.WIDTH, ENCODED),
        "memory": nn.GRU(ENCODED, HIDDEN, bidirectional=True, batch_first=True),
        "hidden": nn.Linear(ENCODED + 2 * HIDDEN, HEAD),
        "output": nn.Linear(HEAD, 40),
    })


def batches(linked, size=BATCH):
    """Bucket whole runs by length. Disconnected frames start new runs."""
    import torch
    ends = (torch.where(~linked)[0] + 1).tolist() + [len(linked) + 1]
    intervals = list(zip([0] + ends[:-1], ends))
    intervals.sort(key=lambda pair: pair[0] - pair[1])
    for i in range(0, len(intervals), size):
        spans = intervals[i:i+size]
        lengths = torch.tensor([b-a for a, b in spans])
        offsets = torch.arange(int(lengths[0]))
        mask = offsets[None, :] < lengths[:, None]
        index = torch.tensor([a for a, _ in spans])[:, None] + offsets[None, :]
        yield index.masked_fill(~mask, 0), mask, lengths


def predict(net, data, batch):
    import torch
    from torch.nn import functional as fn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    index, mask, lengths = batch
    encoded = fn.silu(net["encoder"](data[index]))
    # Packing removes padding from both recurrent directions. Keep a direct
    # path from the current phone to the output for very short releases.
    packed = pack_padded_sequence(encoded, lengths, batch_first=True)
    state, _ = net["memory"](packed)
    context, _ = pad_packed_sequence(state, batch_first=True)
    joint = torch.cat((encoded, context), dim=-1)
    return net["output"](fn.silu(net["hidden"](joint)))


def objective(pred, target, weight, batch):
    import torch.nn.functional as fn
    index, mask, _ = batch
    truth = target[index]
    error = pred - truth
    point = fn.smooth_l1_loss(pred, truth, beta=.12, reduction="none").mean(-1)
    slope = error.diff(dim=2).abs().mean(-1)
    motion = error.diff(dim=1).abs().mean(-1)
    # Padded cells and the transitions into them contribute nothing.
    return (((point * weight[index] + .28 * slope) * mask).sum()
            + .4 * (motion * mask[:, 1:]).sum()) / mask.sum()


def serialize(net):
    def affine(weight, bias):
        return dict(w=weight.flatten().tolist(), b=bias.tolist())

    layers = [affine(net[k].weight, net[k].bias) for k in ("encoder", "hidden", "output")]
    gates = []
    for direction in ("", "_reverse"):
        for term in ("ih", "hh"):
            key = term + "_l0" + direction
            gates.append(affine(getattr(net["memory"], "weight_" + key),
                                getattr(net["memory"], "bias_" + key)))
    return dict(lags=phase_fit.LAGS, layers=layers, gates=gates)


def fit(work):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    cache = work / "cache"
    tournament.check(cache)
    parent = (work / "prior/w12.json").read_bytes()
    if sha256(parent).hexdigest() != lab.INCUMBENT:
        raise ValueError("Unexpected w12 profile")
    frozen = student.network(dict(json.loads(parent), version=2, inputs=376)).requires_grad_(False)
    x, y, kind, linked = contacts.rows(cache, tournament.load(cache, "dimensions"), "train")
    base = frozen(x).clamp(-2.5, 3)
    features = phase_fit.context(x, base, linked)
    target = y - base
    weight = torch.tensor([1., 1.4, 1.5, 1.25, 2.])[kind]
    groups = list(batches(linked))
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    start = monotonic()
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 2:
            optimizer.param_groups[0]["lr"] = .0007
        for i in torch.randperm(len(groups)).tolist():
            optimizer.zero_grad(set_to_none=True)
            prediction = predict(net, features, groups[i])
            loss = objective(prediction, target, weight, groups[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        print("Recurrent epoch", epoch + 1, "elapsed", round(monotonic() - start, 2), flush=True)

    elapsed = monotonic() - start
    net.eval().requires_grad_(False)
    result = serialize(net)
    result.update(seed=SEED, epochs=EPOCHS, batch=BATCH, parent=lab.INCUMBENT,
                  frames=len(features), runs=sum(len(g[2]) for g in groups), fitSeconds=elapsed,
                  parameters=sum(p.numel() for p in net.parameters()))
    del x, features, base
    x, db, linked = lab_fit.ordinary(cache)
    base = frozen(x).clamp(-2.5, 3)
    features = phase_fit.context(x, base, linked)
    delta = torch.empty_like(base)
    for batch in batches(linked):
        index, mask, _ = batch
        delta[index[mask]] = predict(net, features, batch)[mask]
    result.update(validation=len(db), before=(20*base - 60 - db).abs().mean().item(),
                  after=(20*(base + delta).clamp(-2.5, 3) - 60 - db).abs().mean().item())
    (work / "out").mkdir(exist_ok=True)
    (work / "out/recurrent.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    print("Recurrent development MAE in dB", result["before"], result["after"])


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
