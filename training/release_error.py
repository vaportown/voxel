"""Compare reconstructed and dry consonants at their original speech times.

Each event contributes the mean absolute dB change across windows and four
bands. Bands cover [2,4), [4,6), [6,8), [8,11.5) kHz. Floor each band at
-90 dB relative to unit mean square before differencing, including silence.
"""
from math import ceil

RATE = 24000
WINDOW = 192  # 8 ms, 125 Hz spacing
HOP = WINDOW // 2
BINS = (16, 32, 48, 64, 92)
KINDS = ("burst", "fricative")


def measure(source, outputs, events):
    import numpy as np

    if not isinstance(source, np.ndarray) or source.ndim != 1 or not source.size:
        raise ValueError("Expected mono speech")
    for x in (source, *outputs.values()):
        if (not isinstance(x, np.ndarray) or x.shape != source.shape or x.dtype != np.float32
                or not np.isfinite(x).all()):
            raise ValueError("Expected matching finite float32 waveforms")

    spans, centers = [], []
    previous = 0.
    for start, end, kind in events:
        # The final sample count is rounded from the score duration.
        if kind not in (*KINDS, "closure") or not previous <= start < end <= (len(source) + .5) / RATE:
            raise ValueError("Invalid speech event or order")
        previous = end
        if kind == "closure":
            continue
        # Divide each event into equal cells up to a hop long. A short
        # release still has a midpoint, even if it falls between samples.
        left, right = ceil(start * RATE), min(len(source), ceil(end * RATE))
        count = max(1, ceil((right - left) / HOP))
        spans.append((kind, slice(len(centers), len(centers) + count)))
        for i in range(count):
            center = left + (2*i + 1) * (right - left) // (2*count)
            centers.append(min(center, len(source) - 1))

    result = {n: {kind: dict(count=0, sumDb=0.) for kind in KINDS} for n in outputs}
    if not centers:
        return result
    hann = np.hanning(WINDOW + 1)[:-1]
    indices = np.array(centers)[:, None] + np.arange(WINDOW)
    # All measured bins exclude DC and Nyquist. Double their one-sided
    # energy and normalize by FFT length and squared window energy.
    scale = 2 / (WINDOW * np.sum(hann**2))

    def levels(x):
        frames = np.pad(x, HOP)[indices]
        power = np.abs(np.fft.rfft(frames * hann, axis=1))**2
        bands = np.stack([power[:, a:b].sum(axis=1) for a, b in zip(BINS, BINS[1:])], axis=1)
        return 10 * np.log10(np.maximum(bands * scale, 1e-9))

    dry = levels(source)
    for name, x in outputs.items():
        delta = np.abs(levels(x) - dry)
        for kind, frames in spans:
            stats = result[name][kind]
            stats["count"] += 1
            stats["sumDb"] += float(delta[frames].mean())
    return result
