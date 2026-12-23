"""Voiced frame centres in seconds and fundamental frequency in Hz."""


def track(samples):
    """Track a mono 24 kHz waveform in 40 ms windows every 10 ms."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples")
    if len(x) < 960:
        return np.empty(0), np.empty(0)

    # Suppress high-frequency hiss before reducing to 8 kHz. A symmetric
    # filter keeps the window centres aligned to the original waveform.
    kernel = np.hanning(13)
    y = np.convolve(x, kernel / kernel.sum(), mode="same")[::3]
    frames = np.lib.stride_tricks.sliding_window_view(y, 320)[::80]
    frames = frames[:1 + (len(x) - 960) // 240]
    pitch = np.zeros(len(frames))
    min_power = max(1e-8, 1e-5 * np.max(np.abs(y)) ** 2)
    lag = np.arange(1, 104)
    for start in range(0, len(frames), 256):
        block = frames[start:start + 256]
        block = block - block.mean(axis=1, keepdims=True)
        energy = np.cumsum(block * block, axis=1)
        active = np.flatnonzero(energy[:, -1] > 320 * min_power)
        if not len(active):
            continue

        # At each lag compare the two overlapping signals. Normalizing by
        # their combined power also penalizes one-sided transients.
        power = abs(np.fft.rfft(block[active], n=512)) ** 2
        corr = np.fft.irfft(power)[:, lag]
        e = energy[active]
        norm = e[:, 319 - lag] + (e[:, -1:] - e[:, lag - 1])
        score = 2 * corr / np.maximum(norm, 1e-12)
        left, mid, right = score[:, :-2], score[:, 1:-1], score[:, 2:]
        peaks = (mid > left) & (mid >= right)

        # Interpolate peaks before ranking. An integer-period harmonic can
        # otherwise beat a fractional fundamental. Prefer shorter lags when
        # several cycles fit equally well, including above-range candidates.
        shift = np.zeros_like(mid)
        np.divide(right - left, 2 * (2 * mid - left - right), out=shift, where=peaks)
        height = mid + 0.25 * shift * (right - left)
        rank = height - 0.01 * np.log2(lag[1:-1])
        k = np.argmax(np.where(peaks, rank, -np.inf), axis=1)
        best = (np.arange(len(k)), k)
        hz = 8000 / (lag[1:-1][k] + shift[best])
        voiced = peaks[best] & (height[best] >= 0.62) & (hz >= 80) & (hz <= 480)
        pitch[start + active[voiced]] = hz[voiced]

    indices = np.flatnonzero(pitch)
    return (indices + 2) / 100, pitch[indices]
