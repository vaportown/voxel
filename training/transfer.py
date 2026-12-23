"""Differentiable CPU version of trajectory.mjs reconstruct at full strength."""

from array import array
from functools import lru_cache
import math

HOP, WIDTH, FFT, BANDS = 240, 720, 1024, 40


@lru_cache(maxsize=4)
def _noise(size):
    import torch
    # Math.imul keeps the low 32 bits, then JavaScript interprets them as signed.
    state = 521
    values = array("d")
    for _ in range(size):
        state = (1664525 * state + 1013904223) & 0xffffffff
        signed = state if state < 2**31 else state - 2**32
        values.append(signed / 2**31 * 0.0002)
    return torch.frombuffer(values, dtype=torch.float64)


@lru_cache(maxsize=1)
def _filters():
    import torch
    window = torch.hann_window(WIDTH, periodic=True, dtype=torch.float64)
    bins = torch.arange(FFT // 2 + 1)
    mel = torch.log1p(bins.double() * 24000 / FFT / 700) / math.log1p(10000 / 700)
    position = (BANDS - 1) * mel.clamp_max(1)
    left = position.long().clamp_max(BANDS - 2)
    fraction = position - left
    weights = torch.zeros((len(bins), BANDS), dtype=torch.float64)
    weights[bins, left] = 1 - fraction
    weights[bins, left + 1] = fraction
    # Carry the last gain above 10 kHz, but exclude those bins from analysis.
    analysis = weights.clone()
    analysis[10000 * FFT // 24000 + 1:] = 0
    analysis /= analysis.sum(0) * (WIDTH / 2)**2
    analysis[1:] *= 4
    return window, analysis, weights.T


def _overlap(frames, samples):
    from torch.nn.functional import pad
    # Three overlapping hops. Sum oldest first and round after each
    # contribution as in the renderer's Float32Array accumulators.
    first, middle, last = frames.split(HOP, dim=1)
    out = pad(last, (0, 0, 2, 0)).float()
    out = (out + pad(middle, (0, 0, 1, 1))).float()
    out = (out + pad(first, (0, 0, 0, 2))).float()
    return out.flatten()[WIDTH // 2:WIDTH // 2 + samples].double()


def prepare(dry):
    """Reuse the analysis for repeated predictions over one fixed dry take."""
    import torch
    from torch.nn.functional import pad
    if dry.ndim != 1 or not dry.numel() or not torch.isfinite(dry).all():
        raise ValueError("Expected finite mono PCM")
    samples = len(dry)
    count = (samples + HOP - 1) // HOP
    with torch.inference_mode(False):
        window, analysis, interpolation = _filters()
        floor = _noise(1 << (samples - 1).bit_length())[:samples]
    excited = (dry.double() + floor).float().double()
    padded = pad(excited, (WIDTH // 2, WIDTH // 2))
    frames = padded.unfold(0, WIDTH, HOP)[:count]
    spectrum = torch.fft.rfft(frames * window, n=FFT)
    power = spectrum.real.square() + spectrum.imag.square()
    source = 10 * torch.log10((power @ analysis).clamp_min(1e-12))
    norm = _overlap(window.square().expand(count, -1), samples)

    def apply(db):
        if db.shape != (count, BANDS) or not torch.isfinite(db).all():
            raise ValueError("Expected one finite 40-band envelope per 240 samples")
        delta = (db.double() - source).clamp(-120, 60)
        gain = torch.pow(10.0, (delta @ interpolation) / 20)
        gain = gain.masked_fill((db <= -120).all(1, keepdim=True), 0)
        signal = torch.fft.irfft(spectrum * gain, n=FFT)[:, :WIDTH]
        y = _overlap(signal * window, samples) / norm
        limited = y.sign() * (0.9 + 0.1 * torch.tanh((y.abs() - 0.9) * 10))
        return torch.where(y.abs() <= 0.9, y, limited).float()

    return apply


def render(dry, db):
    return prepare(dry)(db)
