"""Encode a heard prefix of a major-key tune. All outputs predict degree changes."""

import math

_MAJOR = (0, 2, 4, 5, 7, 9, 11)


def midi(degree, tonic):
    """Zero is the tonic. divmod keeps the octave correct below it."""
    octave, step = divmod(degree, 7)
    return tonic + 12 * octave + _MAJOR[step]


def _bounded(delta):
    return max(-7, min(7, delta))


def _copy(notes, pair_only=False):
    """Match up to four degrees, longest then most recent, with a heard successor."""
    n = len(notes)
    for size in ((2,) if pair_only else range(min(4, n - 1), 0, -1)):
        for end in range(n - 1, size - 1, -1):
            if notes[end - size:end] == notes[-size:]:
                return size, _bounded(notes[end] - notes[-1])
    return 0, 0


def rules(degrees):
    return {
        "repeat": 0,
        "motion": _bounded(degrees[-1] - degrees[-2]),
        "copy": _copy(degrees)[1],
        "pair": _copy(degrees, pair_only=True)[1],
    }


def features(degrees, beats, tonic, variant):
    """Twelve floats. Each four-slot pitch encoding preserves the tonic and three notes."""
    if len(degrees) < 3 or len(degrees) != len(beats):
        raise ValueError("Expected at least three heard notes with matching durations")
    if any(not 0.5 <= duration <= 4 for duration in beats):
        raise ValueError("Durations must be between half a beat and four beats")
    recent = degrees[-3:]
    if variant == "absolute":
        pitch = [(midi(d, tonic) - 60) / 12 for d in recent]
    elif variant == "interval":
        last = midi(recent[-1], tonic)
        pitch = [(midi(d, tonic) - last) / 12 for d in recent[:2]]
        pitch.append((last - tonic) / 12)
    elif variant in ("degree", "rhythm", "harmony", "motif", "combined"):
        pitch = [d / 7 for d in recent]
    else:
        raise ValueError(f"Unknown pitch encoding {variant!r}")
    result = pitch + [(tonic - 60) / 12] + [0.0] * 8

    if variant in ("rhythm", "combined"):
        # Four-beat cycle starting at the first onset, independent of bar labels.
        phase = math.tau * (sum(beats) % 4) / 4
        result[4:7] = [math.log2(beats[-1]) / 2, math.sin(phase), math.cos(phase)]
    if variant in ("harmony", "combined"):
        # Estimate support for I, IV and V from the three heard notes alone.
        for i, root in enumerate((0, 3, 4)):
            result[7 + i] = sum((d - root) % 7 in (0, 2, 4) for d in recent) / 3
    if variant in ("motif", "combined"):
        length, delta = _copy(degrees)
        result[10:] = [length / 4, delta / 7]
    return result
