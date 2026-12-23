"""Differentiate word recognition through 35 bounded /p/ gains on a frozen speech renderer."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import sys

if __package__:
    from . import recognize
else:
    import recognize


HERE = Path(__file__).parent
FIT = ("contrast", "target")
LIMITS = [3, 8, 8, 3, 2]
SEED, EPOCHS = 508, 8


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def header(mode):
    return dict(mode=mode, run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                recognizer=recognize.PINS["model.safetensors"],
                manifest=sha256((HERE / "feedback-train.json").read_bytes()).hexdigest())


def examples():
    rows = json.loads((HERE / "feedback-train.json").read_bytes())
    if len(rows) != 16:
        raise ValueError("Expected twelve training words and four development words")
    return [dict(split="train" if i < 12 else "development", word=r["words"][0],
                 labels=[frame.replace("_", word) for word in r["words"]])
            for i, r in enumerate(rows) for frame in (r["frame"], "Now we say _.", "Who heard _ here?")]


def load(work, i, example, vocab):
    import numpy as np
    import torch
    path = work / f"feedback-{i}"
    data = json.loads(path.with_suffix(".json").read_bytes())
    x = np.fromfile(path.with_suffix(".f32"), dtype="<f4")
    matrix = np.fromfile(path.with_suffix(".f64"), dtype="<f8")
    a, b = data["start"], data["end"]
    if (not 0 <= a < b <= len(x) or matrix.size != (b-a)*35 or data["limits"] != LIMITS
            or any(data[k] != v for k, v in example.items())
            or not np.isfinite(matrix).all() or not np.isfinite(x).all()):
        raise ValueError("Unexpected feedback example")
    labels = [s[:-1].upper().replace(" ", "|") for s in example["labels"]]
    ids = torch.tensor([vocab[c] for s in labels for c in s])
    return dict(audio=torch.from_numpy(x).double(), basis=torch.from_numpy(matrix.reshape(b-a, 35)),
                start=a, end=b, ids=ids, lengths=list(map(len, labels)), word=data["word"])


def waveform(row, gains):
    import torch
    a, b, pcm = row["start"], row["end"], row["audio"]
    delta = row["basis"].mv(torch.expm1(gains.flatten() * (math.log(10)/20)))
    # Match the JS renderer's final Float32Array assignment.
    region = (pcm[a:b] + delta).clamp(-1, 1).float().double()
    return torch.cat((pcm[:a], region, pcm[b:]))


def resample(x, kernel):
    import torch
    import torch.nn.functional as fn
    # The 1.5 sample stride alternates integer and half-integer positions.
    y = fn.conv1d(x.view(1,1,-1), kernel, padding=48).flatten()
    j = torch.arange(0, 2*len(y), 3)
    left = j//2
    values = y[left] + .5*(j%2)*(y[(left+1).clamp_max(len(y)-1)]-y[left])
    return ((values-values.mean()) / (values.var(unbiased=False)+1e-7).sqrt()).float()


def objective(losses, mode):
    import torch
    if mode == "target":
        return losses[0]
    if mode != "contrast":
        raise ValueError("Unknown feedback mode")
    # Absolute target likelihood keeps a large margin from rewarding
    # deterioration of all four spellings. Emphasize the closest rival.
    rivals = (4 + losses[0] - losses[1:])/2
    return .25*losses[0] + 2*torch.logsumexp(torch.cat((losses.new_zeros(1), rivals)), 0)


def train(work, mode):
    import numpy as np
    import torch
    import torch.nn.functional as fn
    from transformers import Wav2Vec2ForCTC
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    folder = work / "recognizer"
    recognize.assets(folder)
    vocab = json.loads((folder / "vocab.json").read_bytes())
    symbols = {v:k for k,v in vocab.items()}
    net = Wav2Vec2ForCTC.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    net.eval().requires_grad_(False)
    kernel = np.sinc(np.arange(-48,49)*2/3) * np.hanning(97)
    kernel = torch.from_numpy(kernel/kernel.sum()).view(1,1,-1)
    rows = [load(work, i, r, vocab) for i,r in enumerate(examples())]
    bounds = torch.tensor(LIMITS, dtype=torch.float64)[:,None]
    gains = torch.zeros((5,7), dtype=torch.float64, requires_grad=True)

    def score(row, weights, offset=0):
        pcm = waveform(row, weights)
        # Vary only the leading silence during training to avoid learning a
        # lucky phase of the recognition frame grid. Evaluate unshifted audio.
        x = resample(fn.pad(pcm, (offset,0)), kernel)
        raw = net(x[None,:]).logits[0]
        log_probs = raw.log_softmax(-1)[:,None,:].expand(-1,4,-1).contiguous()
        losses = fn.ctc_loss(log_probs, row["ids"], [len(raw)]*4, row["lengths"],
                             blank=vocab["<pad>"], reduction="none")
        return losses, raw

    @torch.no_grad()
    def metrics(items, weights):
        margins, hits, cost = [], 0, []
        for row in items:
            losses, raw = score(row, weights)
            margins.append((losses[1:]-losses[0]).tolist())
            cost.append(float(losses[0]))
            transcript = recognize.decode(raw.argmax(-1).tolist(), symbols)
            hits += row["word"] in transcript.split()
        return dict(samples=len(items), hits=hits, choices=sum(min(m)>0 for m in margins),
                    meanMargin=fmean(map(min,margins)), targetCost=fmean(cost),
                    rivals=[fmean(m[j] for m in margins) for j in range(3)])

    check = torch.tensor([[cap*((j+i)%3-1) for j in range(7)] for i,cap in enumerate(LIMITS)],
                         dtype=torch.float64)
    actual = waveform(rows[0],check).float().numpy()
    np.testing.assert_allclose(actual, np.fromfile(work / "feedback-0-probe.f32", dtype="<f4"),
                               atol=1e-7, rtol=0)
    # Only the first 12 words contribute gradients. Fix the epoch count and
    # optimizer before scoring the other four. No checkpoint search.
    optimizer = torch.optim.Adam([gains], lr=.52)
    rng = random.Random(SEED)
    trace = []
    for epoch in range(EPOCHS):
        order = list(range(36))
        rng.shuffle(order)
        norms = []
        for first in range(0,36,9):
            optimizer.zero_grad()
            for index in order[first:first+9]:
                offset = rng.choice((0,0,120,240,360))
                loss = objective(score(rows[index],gains,offset)[0], mode)
                (loss/9).backward()
            penalty = (.025*gains.square().mean() + .025*gains.diff(dim=1).square().mean()
                       + .015*gains.diff(dim=0).square().mean())
            penalty.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_([gains], 2., error_if_nonfinite=True)))
            optimizer.step()
            with torch.no_grad():
                gains.clamp_(min=-bounds,max=bounds)
        trace.append(fmean(norms))
        print("Finished epoch",epoch+1,"gradient norm",trace[-1])
    if not any(x>0 for x in trace):
        raise ValueError("Missing recognition gradient")
    final = gains.detach().mul(1000).round().div(1000)
    result = dict(header=header(mode), gains=final.tolist(), gradient=trace)
    for key,items in (("train",rows[:36]),("development",rows[36:])):
        result[key] = dict(reference=metrics(items,torch.zeros_like(final)), fitted=metrics(items,final))
        print(key,result[key])
    return result


def publish(work, results):
    if len(results) != 2:
        raise ValueError("Missing feedback fit")
    model, summary = dict(version=1), dict(run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                                           words=12, examples=36, developmentWords=4, epochs=EPOCHS, seed=SEED)
    for mode, fit in zip(FIT,results,strict=True):
        weights = fit["gains"]
        if (fit["header"] != header(mode) or len(weights) != 5 or
                any(len(row) != 7 or any(not abs(x) <= cap for x in row)
                    for cap,row in zip(LIMITS,weights,strict=True)) or len(fit["gradient"]) != EPOCHS):
            raise ValueError("Mismatched feedback fit")
        model[mode] = weights
        summary[mode] = {k:v for k,v in fit.items() if k!="gains"}
    summary["sha256"] = sha256(encode(model)).hexdigest()
    out = work / "out"
    out.mkdir(exist_ok=True)
    (out / "feedback-model.json").write_bytes(encode(model))
    (out / "feedback-report.json").write_bytes(encode(summary))


def main(work, part, parts):
    if part == "collect" and parts == 2:
        roots = [work / ("slice-phase-feedbackfit-"+str(i)) for i in range(2)]
        publish(roots[0],[json.loads((root/"fit.json").read_bytes()) for root in roots])
    elif parts == 2 and part in ("0","1"):
        result = train(work,FIT[int(part)])
        (work/"partial").mkdir()
        (work/"partial/fit.json").write_bytes(encode(result))
    elif parts == 1 and part == "0":
        publish(work,[train(work,mode) for mode in FIT])
    else:
        raise ValueError("Expected one or two fit workers")


if __name__ == "__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
