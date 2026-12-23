"""Compare half-integer and integer partials at the measured oscillator rate.

Positive dB means more energy in the numerator. Strong half-integer partials
can accompany alternating cycles. Noise, pitch modulation, and leakage from
nearby lines can also raise the ratios. These are not octave judgments.
"""


def energy(samples, centers, hz):
    """Return three dB ratios per 40 ms frame, in the supplied center order."""
    import numpy as np
    x, centers, hz = (np.asarray(v, dtype=np.float64) for v in (samples, centers, hz))
    if (any(v.ndim != 1 or not np.isfinite(v).all() for v in (x, centers, hz))
            or centers.shape != hz.shape or np.any((hz < 50) | (hz >= 2000))):
        raise ValueError("Expected mono audio and matched centers and oscillator rates")
    starts = np.rint(centers * 24000) - 480
    if np.any((starts < 0) | (starts + 960 > len(x))):
        raise ValueError("Expected complete 40 ms windows")

    def ratio(a, b):
        return (10 * np.log10(np.maximum(a, 1e-12) / np.maximum(b, 1e-12))).tolist()

    result = dict(oddHalfDb=[], halfDb=[], belowDb=[])
    window = np.hanning(961)[:-1]
    # Zero padding samples the Hann spectrum more densely for interpolation.
    size = 8 * len(window)
    step = 24000 / size
    for i in range(0, len(hz), 64):
        start = starts[i:i+64].astype(int)
        f = hz[i:i+64, None]
        frames = x[start[:, None] + np.arange(960)]
        power = np.abs(np.fft.rfft(frames * window, n=size) * (2 / window.sum())) ** 2
        bins = f * np.arange(.5, 6.1, .5) / step
        lo = bins.astype(int)
        rows = np.arange(len(f))[:, None]
        lines = power[rows, lo] * (1 - (bins - lo)) + power[rows, lo + 1] * (bins - lo)
        result["oddHalfDb"].extend(ratio(lines[:, ::2].sum(1), lines[:, 1::2].sum(1)))
        result["halfDb"].extend(ratio(lines[:, 0], lines[:, 1]))
        # Compare equal-width bands centered on F0/2 and F0, excluding DC.
        freq = step * np.arange(power.shape[1])
        below = (freq >= .25 * f) & (freq < .75 * f)
        fundamental = (freq >= .75 * f) & (freq < 1.25 * f)
        result["belowDb"].extend(ratio((power * below).sum(1), (power * fundamental).sum(1)))
    return result
