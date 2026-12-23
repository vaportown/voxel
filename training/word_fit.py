"""Estimate speaker-relative spectral shape from the training split alone."""
from hashlib import file_digest
from pathlib import Path
import sys

if __package__:
    from . import contacts, tournament as t
else:
    import contacts, tournament as t

# First sixteen non-rest central channels of the v4 contour features.
SYMBOLS = "aeiouɑæɒɔəɚɛɝɪʊʌ"


def templates(x, y):
    """Fit one mean per vowel, balancing tokens of different durations."""
    import torch
    central = x[:, 80:120].argmax(1)
    # Distance from each edge in units of 40 ms. Exclude transitions.
    clear = (x[:, 202:204].amin(1) >= .375)
    # Exclude sentence level and approximate vocal effort using a weighted
    # linear fit of level and tilt on the 40 ordered mel bands.
    axis = torch.linspace(-1., 1., 40, dtype=torch.float64)
    level = y.double() * 20.
    shape = level - level.mean(1, keepdim=True)
    shape -= ((shape @ axis) / axis.square().sum())[:, None] * axis
    # Average over five nearby bands so individual harmonics do not become
    # part of a vowel's learned resonance target.
    smooth = torch.nn.functional.avg_pool1d(shape[:, None], 5, 1, 2, count_include_pad=False)[:, 0]
    means, counts = {}, {}
    for code, symbol in enumerate(SYMBOLS, 1):
        selected = clear & (central == code)
        frames = int(selected.sum())
        if frames < 32:
            continue
        duration = x[selected, 204].double() * 10
        weight = 1. / (duration - 3).clamp_min(1.)
        means[symbol] = weight @ smooth[selected] / weight.sum()
        counts[symbol] = frames
    if len(means) < 2:
        raise ValueError("Insufficient labelled vowel centers")
    mean = torch.stack(list(means.values())).mean(0)
    return dict(counts=counts, center=mean.tolist(),
                shape={s: (m - mean).tolist() for s, m in means.items()})


def fit(work):
    import torch
    torch.set_num_threads(1)
    cache = work / "cache"
    for name in ("dimensions.json", "train.f32"):
        with (cache / name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != t.PINS[name]:
                raise ValueError("Unexpected teacher features")
    x, y, _, _ = contacts.rows(cache, t.load(cache, "dimensions"), "train")
    result = templates(x, y)
    result.update(training=t.PINS["train.f32"], frames=len(x))
    t.bench.save(work / "out/word-vowels.json", result)
    print(result["counts"], flush=True)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
