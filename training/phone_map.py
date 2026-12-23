"""Learn a phone discriminator from cached teacher spectra, excluding text and timing."""
from hashlib import file_digest
from pathlib import Path
import sys

if __package__:
    from . import contacts, phase_conv, tournament as t
else:
    import contacts, phase_conv, tournament as t


def examples(cache, split):
    from torch import arange, cat
    for name in ("dimensions.json", f"{split}.f32"):
        with (cache / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != t.PINS[name]:
                raise ValueError("Unexpected teacher features")
    x, y, _, linked = contacts.rows(cache, t.load(cache, "dimensions"), split)
    # The middle vector in contour.mjs uses channel 0 for silence and 39
    # for a release. A gap starts a new run even within a sentence.
    label = x[:, 80:120].argmax(1)
    if not (label > 0).all():
        raise ValueError("Expected active central phones")
    ids = phase_conv.runs(linked)
    idx = arange(len(ids))
    left, right = idx, idx
    for _ in range(2):
        a, b = (left-1).clamp_min(0), (right+1).clamp_max(len(ids)-1)
        left = a.where(ids[a] == ids, left)
        right = b.where(ids[b] == ids, right)
    y = y - y.mean(1, keepdim=True)
    return cat([y, (y[right]-y[left]) * .5], dim=1), label


def fit(work):
    import torch
    torch.manual_seed(7213)
    torch.set_num_threads(2)
    x, label = examples(work / "cache", "train")
    count = torch.bincount(label, minlength=40)
    active = torch.nonzero(count >= 10).flatten()
    use = count[label] >= 10
    x, label = x[use], label[use]
    target = torch.searchsorted(active, label)
    net = torch.nn.Linear(80, len(active))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.022, weight_decay=.05)
    loss = torch.nn.CrossEntropyLoss(weight=count[active].float().rsqrt())
    for epoch in range(24):
        if epoch == 20:
            optimizer.param_groups[0]["lr"] = .004
        for i in torch.randperm(len(x)).split(2048):
            optimizer.zero_grad(set_to_none=True)
            score = loss(net(x[i]), target[i])
            if not torch.isfinite(score):
                raise ValueError("Invalid classifier loss")
            score.backward()
            optimizer.step()
    with torch.no_grad():
        probe, correct = examples(work / "cache", "probe")
        logits = net(probe)
        guessed = active[logits.argmax(1)]
        accuracy = float((guessed == correct).float().mean())
        majority = float((correct == count.argmax()).float().mean())
        if accuracy <= majority:
            raise ValueError("Classifier did not beat the most frequent training phone")
        print("Training frames, probe frames, classes, frame accuracy, majority baseline",
              len(x), len(probe), len(active), accuracy, majority)
        # Export just the linear map. Rows operate on zero-mean dB units.
        weights = net.weight.reshape(-1, 2, 40)
        weights = ((weights - weights.mean(2, keepdim=True)) / 20).flatten(1)
        result = dict(training=t.PINS["train.f32"], frames=len(x), classes=active.tolist(),
                      probe=len(probe), accuracy=accuracy, majority=majority,
                      weights=weights.tolist(), bias=net.bias.tolist())
        t.bench.save(work / "out/phone-map.json", result)
        t.bench.save(work / "out/phone-test.json", dict(
            input=(probe[:3]*20).tolist(), expected=logits[:3].tolist()))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
