"""Fit shared phone trajectories to text, aligned speech features, or both."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import sys

from . import feedback_fit as feedback, recognize, teacher

MODES = ("joint", "text", "sound")
INVENTORY = list("iɪeɛæaɑɒɔoʊuʌəɜɝɚlɹwjmnŋszʃʒfvθðpbtdkɡhɾʔ") + [c+"+" for c in "pbtdkɡ"]
CAPS = [3]*17 + [5]*(len(INVENTORY)-17)
MANIFEST = "5dc0c19b903a51f76202d9a3a11fb303a5bde766b04d1689be35183c46c8206d"
TRAIN, TOTAL, EPOCHS, SEED = 112, 128, 3, 825
LAYERS = (4, 8)


def header(mode):
    return dict(mode=mode, run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                manifest=MANIFEST, teacher=teacher.PINS["voices/bf_emma.pt"],
                recognizer=recognize.PINS["model.safetensors"], train=TRAIN, development=TOTAL-TRAIN,
                epochs=EPOCHS, seed=SEED, layers=list(LAYERS))


def check_manifest(rows):
    texts = [r["text"] for r in rows]
    if (len(set(texts)) != TOTAL or any(r["split"] != "train" for r in rows)
            or sha256("\n".join(texts).encode()).hexdigest() != MANIFEST):
        raise ValueError("Unexpected training corpus")


def load(work, i, text, vocab):
    import numpy as np
    import torch
    data = json.loads((work / f"{i}-field.json").read_bytes())
    if data["text"] != text or data["inventory"] != INVENTORY or data["caps"] != CAPS:
        raise ValueError("Mismatched phone metadata")

    def read(name):
        x = np.fromfile(work / f"{i}-{name}.f32", dtype="<f4")
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid audio")
        return torch.from_numpy(x)

    pcm = read("source")
    bands = read("channels").reshape(len(pcm),7)
    times, indices = map(np.asarray,zip(*data["points"],strict=True))
    knots = np.array(data["knots"])
    if (not np.all(np.diff(times)>0) or not np.all(np.diff(knots,axis=0)>0)
            or indices[0] or indices[-1] or min(indices)<0 or max(indices)>3*len(CAPS)):
        raise ValueError("Invalid timing")
    pos = np.arange(len(pcm))
    right = np.searchsorted(times,pos,side="right").clip(1,len(times)-1)
    w = ((pos-times[right-1])/(times[right]-times[right-1])).clip(0,1)
    label = text[:-1].upper().replace(" ","|")
    return dict(pcm=pcm, bands=bands, teacher=read("teacher"), knots=knots,
                left=torch.from_numpy(indices[right-1]), right=torch.from_numpy(indices[right]),
                w=torch.from_numpy(w[:,None]), ids=torch.tensor([vocab[c] for c in label]))


def waveform(row, gains):
    import torch
    table = torch.expm1(gains * (math.log(10)/20))
    table = torch.cat((table.new_zeros((1,7)),table))
    w = row["w"]
    scale = (1-w)*table[row["left"]] + w*table[row["right"]]
    return (row["pcm"] + (scale*row["bands"]).sum(dim=1)).clamp(-1,1).float()


def correspondence(knots, length, reference, offset):
    # The frozen encoder has a 400-sample receptive field and a 320-sample
    # stride at 16 kHz. Sample features at window centres, on each native clock.
    import numpy as np
    t = (199.5 + 320*np.arange(length))/16000 - offset/24000
    keep = (t>=knots[0,0]) & (t<knots[-1,0])
    position = (np.interp(t[keep],knots[:,0],knots[:,1])*16000-199.5)/320
    if not keep.any() or reference < 2:
        raise ValueError("No aligned speech features")
    return np.flatnonzero(keep), position.clip(0,reference-1)


def acoustic_loss(features, target, knots, offset):
    import torch
    import torch.nn.functional as fn
    indices, pos = correspondence(knots, features.shape[1], target.shape[1], offset)
    left = torch.as_tensor(pos).long().clamp_max(target.shape[1]-2)
    w = torch.as_tensor(pos-left.numpy(),dtype=features.dtype)[None,:,None]
    other = target[:,left]*(1-w)+target[:,left+1]*w
    return 1-fn.cosine_similarity(features[:,indices],other,dim=-1).mean()


def objective(text, sound, mode):
    if mode == "text":
        return text
    if mode == "sound":
        return 24*sound
    if mode == "joint":
        return text+24*sound
    raise ValueError("Unknown training objective")


def train(work, mode):
    import numpy as np
    import torch
    import torch.nn.functional as fn
    from transformers import Wav2Vec2ForCTC
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    manifest = json.loads((work/"manifest.json").read_bytes())
    check_manifest(manifest)
    folder = work/"recognizer"
    recognize.assets(folder)
    vocab = json.loads((folder/"vocab.json").read_bytes())
    model = Wav2Vec2ForCTC.from_pretrained(folder,local_files_only=True,use_safetensors=True)
    model.eval().requires_grad_(False)
    kernel = np.sinc(np.arange(-48,49)*2/3)*np.hanning(97)
    kernel = torch.from_numpy(kernel/kernel.sum()).view(1,1,-1)
    rows = [load(work,i,r["text"],vocab) for i,r in enumerate(manifest)]
    gains = torch.zeros((3*len(CAPS),7),dtype=torch.float64,requires_grad=True)
    caps = torch.tensor(CAPS).repeat_interleave(3)[:,None]
    probe = (torch.arange(len(gains))[:,None]+torch.arange(7))%7-3
    expected = np.fromfile(work/"0-probe.f32",dtype="<f4")
    np.testing.assert_allclose(waveform(rows[0],probe.double()).numpy(),expected,atol=1.2e-7,rtol=0)

    def encode(samples):
        inp = feedback.resample(samples.double(), kernel)
        out = model(inp[None,:],output_hidden_states=True)
        return out.logits[0],torch.stack([out.hidden_states[k][0] for k in LAYERS])

    with torch.no_grad():
        for r in rows:
            r["target"] = encode(r.pop("teacher"))[1]

    def costs(r, weights, offset):
        pcm = waveform(r,weights)
        logits, features = encode(fn.pad(pcm,(offset,0)))
        text = fn.ctc_loss(logits.log_softmax(-1)[:,None,:],r["ids"],[len(logits)],
                           [len(r["ids"])],blank=vocab["<pad>"],reduction="mean")
        return text, acoustic_loss(features,r["target"],r["knots"],offset)

    @torch.no_grad()
    def diagnostics(weights):
        losses = [costs(row, weights, 0) for row in rows[TRAIN:]]
        return dict(zip(("ctc","cosineDistance"),[fmean(map(float,a)) for a in zip(*losses,strict=True)]))

    before = diagnostics(gains)
    opt = torch.optim.Adam([gains],lr=.42)
    rng = random.Random(SEED)
    trace = []
    for epoch in range(EPOCHS):
        order = list(range(TRAIN))
        rng.shuffle(order)
        norms = []
        for first in range(0,TRAIN,8):
            opt.zero_grad()
            for i in order[first:first+8]:
                text,sound = costs(rows[i],gains,rng.choice((0,0,120,240,360)))
                (objective(text,sound,mode)/8).backward()
            # Smooth adjacent bands and phases within each phone, never across
            # phones. Entirely unseen phone identities retain zero correction.
            penalty = .006*gains.square().mean()+.006*gains.diff(dim=1).square().mean()
            penalty += .005*gains.view(-1,3,7).diff(dim=1).square().mean()
            penalty.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_([gains],1.,error_if_nonfinite=True)))
            opt.step()
            with torch.no_grad():
                gains.clamp_(min=-caps,max=caps)
        trace.append(fmean(norms))
        print(mode, "epoch",epoch+1,"gradient",trace[-1],flush=True)
    final = gains.detach().mul(1000).round().div(1000)
    return dict(header=header(mode), gains=final.tolist(),gradient=trace,
                before=before,after=diagnostics(final))


def collect(work):
    model = dict(version=1, inventory=INVENTORY)
    report = dict(run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"])
    for i, mode in enumerate(MODES):
        path = work/f"slice-phase-fieldfit-{i}"/"fit.json"
        data = json.loads(path.read_bytes())
        weights = data.pop("gains")
        if (data["header"] != header(mode) or len(weights)!=3*len(CAPS)
                or len(data["gradient"])!=EPOCHS or not all(x>0 for x in data["gradient"])
                or any(len(row)!=7 or any(not abs(x)<=CAPS[k//3] for x in row)
                       for k,row in enumerate(weights))):
            raise ValueError("Unexpected phone fit")
        model[mode] = weights
        report[mode] = data
    raw = feedback.encode(model)
    report["sha256"] = sha256(raw).hexdigest()
    out = work/"slice-phase-fieldfit-0"/"out"
    out.mkdir(exist_ok=True)
    (out/"field-model.json").write_bytes(raw)
    (out/"field-report.json").write_bytes(feedback.encode(report))


if __name__=="__main__":
    work, part, parts = Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    if parts != len(MODES) or part not in ("0","1","2","collect"):
        raise ValueError("Expected one worker per objective")
    if part=="collect":
        collect(work)
    else:
        result = train(work,MODES[int(part)])
        (work/"partial").mkdir()
        (work/"partial/fit.json").write_bytes(feedback.encode(result))
