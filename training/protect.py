"""Return short consonant cues from the physical speech signal after Vocos."""
import json
import math
from pathlib import Path
from time import monotonic

if __package__:
    from . import field_audit
else:
    import field_audit

RATE = 24000
MODES = ("pr1", "pr2", "pr3")
NAMES = (*MODES, "vc1", "fd1", "sm2", "teacher")
PANELS = {"fieldprotect": "protect", "fieldretain": "retain"}


def sentences(lane):
    path = Path(__file__).with_name(PANELS[lane] + "-lines.json")
    return field_audit.panel(json.loads(path.read_bytes()), NAMES)


def gate(size, events):
    """Crossfade into the source in 4 ms and back to Vocos in 12 ms."""
    import numpy as np
    mask = np.zeros(size)
    previous = 0
    for start, end, kind in events:
        if (kind not in ("burst", "fricative", "closure") or not previous <= start < end
                or not math.isfinite(end) or end > (size + .5) / RATE):
            raise ValueError("Invalid consonant interval")
        previous = end
        if kind == "closure":
            continue
        left, right = round(start * RATE), round(end * RATE)
        before, after = 96, 288
        first, last = max(0, left - before), min(size, right + after)
        pos = np.arange(first, last)
        u = np.minimum(1., np.minimum((pos-left+before) / before, (right+after-pos) / after))
        mask[first:last] = np.maximum(mask[first:last], .5 - .5*np.cos(np.pi*u))
    return mask


def high(signal):
    """Symmetric FIR difference. Keep the decoder's low harmonics."""
    import numpy as np
    t = np.arange(-48, 49)
    low = np.sinc(2 * 1600 * t / RATE) * np.hanning(len(t))
    return signal - np.convolve(signal, low / low.sum(), mode="same")


def magnitudes(source, decoded):
    """Match short-time magnitudes above 1.6 kHz using decoder phase."""
    import numpy as np
    n, hop = 256, 64
    win = np.hanning(n+1)[:-1]
    def stft(x):
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, n), n)[::hop]
        return np.fft.rfft(windows*win)
    spec = stft(decoded)
    # Bound boosts to 12 dB and avoid dividing by near-zero coefficients.
    gain = np.clip(np.abs(stft(source)) / np.maximum(np.abs(spec), 1e-6), .25, 4.)
    freq = np.fft.rfftfreq(n, 1/RATE)
    change = spec * (gain-1) * np.clip((freq-1300)/600, 0, 1)
    blocks = np.fft.irfft(change)*win
    out = np.zeros(len(source)+2*n)
    for k in range(n//hop):
        flat = blocks[k::n//hop].ravel()
        out[k*hop:k*hop+len(flat)] += flat
    # Four overlapping squared Hann windows sum to 1.5.
    return out[n:-n] / 1.5


def restore(source, decoded, events, mode="pr1"):
    import numpy as np
    if (mode not in MODES or source.ndim != 1 or source.shape != decoded.shape or len(source) < 480
            or any(not np.isfinite(x).all() or np.abs(x).max() > 1 for x in (source, decoded))):
        raise ValueError("Invalid speech reconstruction inputs")
    mask = gate(len(source), events)
    if not mask.any():
        return decoded.copy()
    difference = source.astype(float) - decoded
    if mode == "pr1":
        difference = high(difference)
    elif mode == "pr3":
        difference = magnitudes(source, decoded)
    # Reduce only the local correction if it would exceed the available
    # headroom. Untouched vowels and pauses retain the exact decoder output.
    active = mask > 0
    out = decoded.copy()
    out[active] = np.clip(decoded[active] + mask[active]*difference[active], -.999, .999)
    return out


def render(work, assigned, rows, info, path, *, regression):
    import numpy as np
    if __package__:
        from . import release_error, vocoder
    else:
        import release_error, vocoder

    synth = vocoder.predictor(work)
    for i in assigned:
        item = info[str(i)]
        raw = item["metrics"]
        expected = ["pr1", "vc1", "sm2"] if regression else list(NAMES)
        if regression and "base" in rows[i]["names"]:
            expected.append("base")
        if rows[i]["names"] != expected or set(raw) != {"fd1", "sm2"} | ({"base"} if "base" in expected else set()):
            raise ValueError("Unexpected consonant comparison")
        source = np.fromfile(path(i, "fd1"), dtype="<f4")
        if len(source) != item["samples"]:
            raise ValueError("Incomplete source render")
        events = item["obstruents"]
        start = monotonic()
        decoded = synth(source)
        decode_ms = (monotonic() - start)*1000
        signals = {"vc1": decoded}
        times = {"vc1": 0.}
        for mode in MODES:
            if mode in expected:
                start = monotonic()
                signals[mode] = restore(source, decoded, events, mode)
                times[mode] = (monotonic() - start)*1000
        cue = release_error.measure(source, signals, events)
        for name, x in signals.items():
            if x.shape != source.shape or not np.isfinite(x).all() or not 0 < np.abs(x).max() <= 1:
                raise ValueError("Invalid consonant render")
            x.tofile(path(i, name))
            raw[name] = dict(ms=raw["fd1"]["ms"] + decode_ms + times[name],
                             peak=float(np.abs(x).max()), rms=float(np.sqrt((x.astype(float)**2).mean())),
                             rail=int((np.abs(x) >= .999).sum()), seconds=len(x)/RATE,
                             vocoderMs=decode_ms, correctionMs=times[name], cue=cue[name])
        item["metrics"] = {n: raw[n] for n in expected if n != "teacher"}
