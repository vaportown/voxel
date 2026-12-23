"""Measure 40 clips from VocalSet 1.0, Wilkins, Seetharaman, Wahl, and Pardo.

https://zenodo.org/records/1193957 (CC BY 4.0). vocalset.json lists the ZIP
directory's local header offset, compressed size, WAV size, and CRC-32 in order.
Each inclusive end precedes the following local header. Only download the
selected ranges into scratch space. No audio is needed at playback time.
"""

from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
import wave
import zlib

import numpy as np

if __package__:
    from .fit import RATE, spectrum
else:
    from fit import RATE, spectrum

URL = "https://zenodo.org/api/records/1193957/files/VocalSet.zip/content"
IPA = {"a": "ɑ", "e": "ɛ", "i": "i", "o": "o", "u": "u"}
SPLIT = {"f6": "train", "m2": "train", "m11": "train", "f7": "test"}


def fetch(cache, start, end):
    size = end - start + 1
    if not (0 <= start <= end < 2077087366 and size <= 3_500_000):
        raise ValueError("Invalid VocalSet archive range")
    path = cache / f"{start}-{end}.part"
    if path.is_file() and path.stat().st_size == size:
        return path.read_bytes()
    response = subprocess.run([
        "curl", "-q", "--fail", "--silent", "--show-error", "--location",
        "--proto", "=https", "--proto-redir", "=https", "--retry", "1",
        "--connect-timeout", "10", "--max-time", "40", "--max-filesize", str(size),
        "--range", f"{start}-{end}", "--output", str(path), "--write-out", "%{http_code}", URL,
    ], check=True, capture_output=True, text=True)
    if response.stdout != "206" or path.stat().st_size != size:
        raise ValueError(f"VocalSet did not return the requested range {start}-{end}")
    return path.read_bytes()


def member(blob, base, name, entry):
    offset, compressed, size, crc = entry
    pos = offset - base
    if not (0 < size <= 1_000_000 and 0 < compressed <= 1_000_000 and 0 <= pos <= len(blob) - 30):
        raise ValueError(f"Invalid ZIP bounds for {name}")
    magic, flags, method, n, extra = struct.unpack_from("<4s2xHH16xHH", blob, pos)
    label = pos + 30
    data = label + n + extra
    if (magic != b"PK\x03\x04" or flags != 8 or method != 8 or
            blob[label:label + n] != name.encode("ascii") or data + compressed > len(blob)):
        raise ValueError(f"Unexpected ZIP entry for {name}")
    decoder = zlib.decompressobj(-15)
    wav = decoder.decompress(blob[data:data + compressed], size + 1)
    if (not decoder.eof or decoder.unused_data or len(wav) != size or
            zlib.crc32(wav) != int(crc, 16)):
        raise ValueError(f"Corrupt VocalSet member {name}")
    return wav


def resample(wav):
    with wave.open(BytesIO(wav)) as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, 44100):
            raise ValueError("Expected 44.1 kHz mono 16-bit VocalSet PCM")
        pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2") / 32768
    # Discard frequencies above the renderer's Nyquist limit before decimation.
    kernel = np.sinc(np.arange(-48, 49) * RATE / 44100) * np.hanning(97)
    low = np.convolve(pcm, kernel / kernel.sum(), mode="same")
    return np.interp(np.arange(0, len(low), 44100 / RATE), np.arange(len(low)), low)


def pitch_track(x):
    """Estimate fractional MIDI from 40 ms frames stepped by 10 ms."""
    width = RATE // 25
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::RATE // 100]
    frames = frames - frames.mean(axis=1, keepdims=True)
    # Normalize both overlapping parts at every lag. Search beyond the
    # accepted pitch range to reduce octave errors near its lower edge.
    lag = np.arange(20, 260)
    power = abs(np.fft.rfft(frames, n=2048)) ** 2
    corr = np.fft.irfft(power, n=2048)[:, lag]
    energy = np.cumsum(frames ** 2, axis=1)
    norm = energy[:, width - lag - 1] * (energy[:, -1:] - energy[:, lag - 1])
    corr /= np.sqrt(np.maximum(norm, 1e-20))
    mid = corr[:, 1:-1]
    peaks = (mid > corr[:, :-2]) & (mid >= corr[:, 2:])
    best = np.max(np.where(peaks, mid, 0), axis=1, keepdims=True)
    # Use the first near-maximum peak to avoid selecting multiple periods.
    k = 1 + np.argmax(peaks & (mid >= best - .04), axis=1)
    rows = np.arange(len(k))
    a, b, c = (corr[rows, k + j] for j in (-1, 0, 1))
    period = lag[k] + .5 * (c - a) / np.maximum(2 * b - a - c, 1e-12)
    voiced = peaks.any(axis=1) & (b > .75) & (energy[:, -1] > .0005 * energy[:, -1].max())
    midi = 69 + 12 * np.log2(RATE / (440 * np.where(voiced, period, 1)))
    return np.where(voiced, midi, np.nan), b


def modulation(track):
    """Fit a sinusoid to detrended cents, reporting peak amplitude, not range."""
    t = np.arange(len(track)) / 100
    t -= t.mean()
    cents = 100 * (track - track.mean())
    cents -= t * (t @ cents) / (t @ t)
    frequencies = np.arange(3.5, 8.51, .1)
    phase = 2 * np.pi * frequencies[:, None] * t
    waveforms = np.exp(1j * phase)
    amplitude = 2 * np.abs(waveforms @ cents) / len(t)
    k = amplitude.argmax()
    # Suppress weak fluctuations and irregular pitch movement. The file
    # label is independent of whether this window has detectable vibrato.
    if amplitude[k] < 10 or amplitude[k] ** 2 < np.mean(cents ** 2):
        return None, None
    return round(float(frequencies[k]), 1), round(float(amplitude[k]), 2)


def notes(x, *, audio=False):
    """Yield pitch with spectral measurements or the corresponding 800 ms PCM."""
    midi, quality = pitch_track(x)
    candidates = []
    for start in range(0, len(midi) - 79, 5):
        pitches = midi[start:start + 80]
        valid = np.flatnonzero(np.isfinite(pitches))
        if len(valid) < 76:
            continue
        track = np.interp(np.arange(80), valid, pitches[valid])
        pitch = float(track.mean())
        if not 48 <= pitch <= 80 or np.max(abs(track - pitch)) > 1.55:
            continue
        if abs(track[:20].mean() - track[-20:].mean()) > .6:
            continue
        confidence = quality[start:start + 80].mean()
        candidates.append((confidence, start, pitch, track))

    # Keep at most three well-separated pitches per take. Use the central
    # 400 ms for timbre and all 800 ms to detect periodic pitch variation.
    chosen = []
    for _, start, pitch, track in sorted(candidates, reverse=True):
        if any(abs(start - j) < 80 or abs(pitch - p) < 1.5 for j, p in chosen):
            continue
        center = (start + 40) / 100 + .02
        if audio:
            middle = round(center * RATE)
            half = RATE * 2 // 5
            yield pitch, x[middle - half:middle + half]
        else:
            yield pitch, spectrum(x, center - .2, center + .2), modulation(track)
        chosen.append((start, pitch))
        if len(chosen) == 3:
            break


def recordings(work, split=None):
    cache = Path(work) / "vocalset"
    cache.mkdir(parents=True, exist_ok=True)
    index = json.loads(Path(__file__).with_suffix(".json").read_text())
    for folder, group in index.items():
        members = group["members"]
        if split and not any(SPLIT[name.split("_", 1)[0]] == split for name in members):
            continue
        start = min(entry[0] for entry in members.values())
        blob = fetch(cache, start, group["end"])
        for name, entry in members.items():
            singer, exercise, technique, vowel = Path(name).stem.split("_")
            if split and SPLIT[singer] != split:
                continue
            if (exercise, technique) not in {("long", "straight"), ("arpeggios", "vibrato")}:
                raise ValueError(f"Unexpected exercise in {name}")
            x = resample(member(blob, start, folder + name, entry))
            yield singer, technique, IPA[vowel], x


def examples(work):
    rows = []
    seen = set()
    for singer, technique, ipa, x in recordings(work):
        for pitch, target, (hz, cents) in notes(x):
            seen.add((singer, technique))
            rows.append(dict(split=SPLIT[singer], ipa=ipa, pitch=pitch, target=target,
                             singer=singer, technique=technique,
                             vibrato_hz=hz, vibrato_cents=cents))
    if seen != {(s, t) for s in SPLIT for t in ("straight", "vibrato")}:
        raise ValueError(f"Missing usable VocalSet windows, found {sorted(seen)}")
    return rows
