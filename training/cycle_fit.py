"""Learn four periodic power fractions from aligned, training-only speech."""
from hashlib import sha256
import json
from pathlib import Path
import sys

RATE = 24000
WIDTH = 960
BANDS = ((0, 1000), (1000, 3000), (3000, 6000), (6000, 10000))
FIT = 56
SEED = 1097
# SHA-256 of newline-separated text fields in conversation.json, split=train.
TRAIN = "c8ad630452718e270c04cc8429c25d4040b7e3f153b6a7f6dfe07f9929a69fd1"


def check_manifest(rows):
    if (len(rows) != 64 or any(r.get("split") != "train" for r in rows)
            or sha256("\n".join(r["text"] for r in rows).encode()).hexdigest() != TRAIN):
        raise ValueError("Expected 64 training sentences in corpus order")


def pitch_at(samples, times):
    import numpy as np
    import parselmouth
    track = parselmouth.Sound(samples, sampling_frequency=RATE).to_pitch_ac(
        time_step=.005, pitch_floor=75, pitch_ceiling=600)
    # Leave unvoiced and uncovered edge frames at zero. Interpolating
    # through an unvoiced interval would invent subharmonic periods.
    axis = track.xs()
    i = np.rint((times - axis[0]) / track.dx).astype(int)
    covered = (i >= 0) & (i < len(axis))
    hz = np.zeros(len(times))
    hz[covered] = track.selected_array["frequency"][i[covered]]
    return hz


def periodicity(samples, times, hz):
    """Evaluate normalized band autocorrelation at a fractional pitch lag."""
    import numpy as np
    times, hz = np.asarray(times), np.asarray(hz)
    if (samples.ndim != 1 or len(samples) < WIDTH or not np.isfinite(samples).all()
            or times.ndim != 1 or times.shape != hz.shape or not len(times)
            or not np.all((times >= 0) & (times <= len(samples) / RATE))
            or not np.all((hz == 0) | ((hz >= 75) & (hz <= 600)))):
        raise ValueError("Invalid waveform, alignment, or pitch track")
    output = np.zeros((len(times), len(BANDS)), dtype=np.float32)
    voiced = np.flatnonzero(hz)
    if not len(voiced):
        return output
    centers = np.rint(times[voiced] * RATE).astype(int)
    x = np.pad(samples.astype(np.float64), WIDTH // 2)[centers[:, None] + np.arange(WIDTH)]
    x -= x.mean(axis=1, keepdims=True)
    window = np.hanning(WIDTH)
    size = 2048
    freq = np.fft.rfftfreq(size, 1 / RATE)
    power = abs(np.fft.rfft(x * window, n=size)) ** 2
    # The cosine transform of power gives autocorrelation. Evaluate it
    # directly at 1/F0 rather than rounding to a whole sample, which would
    # suppress coherent energy in the highest band.
    lag = 1. / hz[voiced]
    cosine = np.cos(2 * np.pi * lag[:, None] * freq)
    # A tapered periodic signal loses overlap as lag grows. Divide by
    # the autocorrelation of that same taper at the same lag.
    ac = np.fft.irfft(abs(np.fft.rfft(window, n=size)) ** 2, n=size)
    overlap = np.interp(lag * RATE, np.arange(WIDTH), ac[:WIDTH]) / ac[0]
    # Ignore inaudible bands and leakage from much stronger neighbours.
    floor = np.maximum(1e-10 * size * ac[0] / 2, 1e-8 * power.sum(axis=1))
    for k, (low, high) in enumerate(BANDS):
        bins = (freq >= low) & (freq < high) & (freq > 0)
        energy = power[:, bins].sum(axis=1)
        corr = (power[:, bins] * cosine[:, bins]).sum(axis=1)
        reliable = energy > floor
        output[voiced[reliable], k] = np.clip(corr[reliable] / (energy[reliable] * overlap[reliable]), 0, 1)
    return output


def examples(work, index):
    import numpy as np
    samples = np.fromfile(work / f"{index}-teacher.f32", dtype="<f4")
    records = json.loads((work / f"{index}-mapping.json").read_bytes())
    if not records or not np.isfinite(samples).all() or len(samples) < WIDTH:
        raise ValueError("Expected mapped frames and finite teacher samples")
    t, features = zip(*records, strict=True)
    times, x = np.asarray(t, dtype=np.float64), np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all() or not np.isfinite(times).all():
        raise ValueError("Expected finite feature vectors and aligned times")
    return x, periodicity(samples, times, pitch_at(samples, times))


def fold(w1, b1, w2, b2, center, scale):
    """Absorb training feature normalization into the first affine layer."""
    first = w1.astype(float) / scale
    return dict(w1=first.tolist(), b1=(b1 - first @ center).tolist(),
                w2=w2.tolist(), b2=b2.tolist())


def predict(x, net):
    import numpy as np
    hidden = np.tanh(x @ np.asarray(net["w1"]).T + net["b1"])
    logits = hidden @ np.asarray(net["w2"]).T + net["b2"]
    return 1 / (1 + np.exp(-np.clip(logits, -80, 80)))


def train(x, y):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .15)
    features = torch.from_numpy((x - center) / scale)
    targets = torch.from_numpy(y)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 24), torch.nn.Tanh(),
                                torch.nn.Linear(24, 4), torch.nn.Sigmoid())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for epoch in range(24):
        if epoch == 17:
            optimizer.param_groups[0]["lr"] = .00075
        for batch in torch.randperm(len(x)).split(192):
            loss = (model(features[batch]) - targets[batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        net = fold(*(p.detach().numpy() for p in model.parameters()), center, scale)
        if not np.allclose(predict(x, net), model(features).numpy(), atol=2e-5):
            raise ValueError("Exported periodicity network differs from training predictions")
    return net


def metrics(train_y, valid_y, predicted):
    import numpy as np
    mean = train_y.mean(axis=0)
    error, reference = predicted - valid_y, mean - valid_y
    bands = []
    for j, (low, high) in enumerate(BANDS):
        e, b = error[:, j], reference[:, j]
        bands.append(dict(lowHz=low, highHz=high, mae=float(abs(e).mean()), meanMae=float(abs(b).mean()),
                          rmse=float(np.sqrt((e*e).mean())), meanRmse=float(np.sqrt((b*b).mean()))))
    return dict(trainMean=mean.tolist(), bands=bands)


def main(work):
    import numpy as np
    rows = json.loads((work / "manifest.json").read_bytes())
    check_manifest(rows)
    # Split by sentence before normalization or fitting. Use the last
    # eight sentences only for evaluation with the exported weights.
    def load(indices):
        pairs = [examples(work, i) for i in indices]
        return tuple(np.concatenate(parts) for parts in zip(*pairs, strict=True))
    x, y = load(range(FIT))
    net = train(x, y)
    vx, vy = load(range(FIT, len(rows)))
    report = metrics(y, vy, predict(vx, net))
    report.update(trainSentences=FIT, validationSentences=len(rows) - FIT,
                  trainFrames=len(x), validationFrames=len(vx), features=x.shape[1],
                  seed=SEED, trainingText=TRAIN)
    out = work / "out"
    out.mkdir(exist_ok=True)
    for name, data in (("cycle-net", net), ("cycle-fit", report)):
        (out / f"{name}.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
