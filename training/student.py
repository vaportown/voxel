"""Fine-tune a copy of the speech envelope through a frozen CPU recognizer."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import recognize, transfer
else:
    import recognize, transfer

HERE = Path(__file__).resolve().parent


def network(manifest):
    import torch
    if manifest["version"] != 2 or len(manifest["layers"]) != 3:
        raise ValueError("Expected the speech context model")
    layers = []
    n = manifest["inputs"]
    with torch.no_grad():
        for layer in manifest["layers"]:
            linear = torch.nn.Linear(n, len(layer["b"]))
            linear.bias.copy_(torch.tensor(layer["b"]))
            linear.weight.copy_(torch.tensor(layer["w"]).view_as(linear.weight) * layer["s"])
            layers.extend([linear, torch.nn.SiLU()])
            n = len(layer["b"])
    if n != 40:
        raise ValueError("Expected forty output bands")
    return torch.nn.Sequential(*layers[:-1])


def snapshot(net, path):
    import torch
    layers = []
    for layer in net:
        if isinstance(layer, torch.nn.Linear):
            w = layer.weight.detach()
            scale = w.abs().max().item() / 127
            quantized = (w/scale).round().clamp(-127, 127).to(torch.int8)
            layers.append(dict(w=quantized.flatten().tolist(), b=layer.bias.tolist(), s=scale))
    path.write_text(json.dumps(dict(version=2, layers=layers), allow_nan=False))


def resample(pcm):
    """The same band limit and sample centres as recognize.recognizer."""
    import torch
    t = torch.arange(-48, 49, dtype=pcm.dtype)
    kernel = torch.sinc(t * (2/3)) * torch.hann_window(97, periodic=False, dtype=pcm.dtype)
    x = torch.nn.functional.conv1d(pcm[None, None], (kernel/kernel.sum())[None, None],
                                   padding=48).flatten()
    at = torch.arange(0, len(x), 1.5)
    i = at.long()
    return torch.lerp(x[i], x[(i+1).clamp_max(len(x)-1)], at-i)


def text_loss(work):
    import torch
    from transformers import Wav2Vec2ForCTC
    folder = work / "recognizer"
    recognize.assets(folder)
    model = Wav2Vec2ForCTC.from_pretrained(folder, local_files_only=True,
                                           use_safetensors=True).eval().requires_grad_(False)
    vocab = json.loads((folder / "vocab.json").read_text())

    def loss(pcm, text):
        ids = torch.tensor([vocab[c] for c in text[:-1].upper().replace(" ", "|")])
        x = resample(pcm)
        x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
        logits = model(x[None]).logits.log_softmax(-1).transpose(0, 1)
        return torch.nn.functional.ctc_loss(logits, ids, [len(logits)], [len(ids)],
                                            blank=vocab["<pad>"])
    return loss


def train(work):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1321)
    subprocess.run(["node", "student.mjs", work], cwd=HERE, check=True)
    data = json.loads((work / "student.json").read_text())
    rows = data["rows"]
    training = [r["text"] for r in json.loads((HERE / "conversation.json").read_text())
                if r["split"] == "train"]
    training += [r["text"] for r in json.loads((HERE / "extended.json").read_text())]
    if len(rows) != 240 or [r["text"] for r in rows] != training:
        raise ValueError("Expected only the 240 original training sentences")
    loss = text_loss(work)
    net = network(data)
    reference = deepcopy(net).requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00045, weight_decay=0.01)
    stats = dict(sentences=len(rows), epochs=[])
    for epoch, name in enumerate(("first", "second")):
        if epoch:
            optimizer.param_groups[0]["lr"] *= 0.55
        metrics = []
        for step, i in enumerate(torch.randperm(len(rows)).tolist(), 1):
            row = rows[i]
            def load(kind):
                return torch.from_numpy(np.fromfile(work / f"fit-{i}-{kind}.f32", dtype="<f4"))
            dry = load("dry")
            x = load("features").view(row["frames"], data["inputs"])
            voiced = x.any(dim=1)
            db = (net(x)*20 - 60).clamp(-110, 0)
            anchor = (reference(x)*20 - 60).clamp(-110, 0)
            drift = (db[voiced] - anchor[voiced]).square().mean()
            pcm = transfer.render(dry, db.masked_fill(~voiced[:, None], -120))
            ctc = loss(pcm, row["text"])
            # Accumulate four utterances per update. Restrict departures from
            # the original level trajectories even when recognition improves.
            objective = ctc + 0.025*drift
            if not torch.isfinite(objective):
                raise ValueError("Invalid speech loss")
            (objective / 4).backward()
            if step % 4 == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            metrics.append([ctc.item(), drift.sqrt().item()])
            if step % 40 == 0:
                print(name, step, np.mean(metrics, axis=0), flush=True)
        ctc, drift = np.mean(metrics, axis=0)
        stats["epochs"].append(dict(name=name, training_ctc=float(ctc), drift_db=float(drift)))
        snapshot(net, work / (name+".json"))
    (work / "tuning.json").write_text(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    train(Path(sys.argv[1]).resolve())
