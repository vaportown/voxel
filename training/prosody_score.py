"""Compare phrase duration and register-independent pitch shape on held-out text."""

if __package__:
    from . import pitch
else:
    import pitch


def _measure(path):
    import numpy as np

    if path.is_symlink() or not path.is_file() or path.stat().st_size % 4:
        raise ValueError(f"Expected a mono float32 take at {path.name}")
    samples = np.fromfile(path, dtype="<f4")
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"Invalid audio in {path.name}")

    # The first and last active 10 ms blocks include unvoiced consonants.
    # Keep pauses within the phrase. Use the same -42 dB cutoff as the trainer.
    blocks = np.pad(samples, (0, -len(samples) % 240)).reshape(-1, 240)
    power = np.mean(blocks.astype(np.float64) ** 2, axis=1)
    active = np.flatnonzero(power > power.max() * 10 ** -4.2)
    if not len(active):
        raise ValueError(f"Silent take in {path.name}")
    start = 240 * active[0]
    end = min(len(samples), 240 * (active[-1] + 1))

    times, hz = pitch.track(samples[start:end])
    if len(times) < 2:
        raise ValueError(f"Insufficient voiced frames in {path.name}")
    # Span the first through last voiced centres. Linear interpolation
    # bridges gaps and preserves the relative timing of the voiced regions.
    grid = np.linspace(times[0], times[-1], 101)
    contour = np.interp(grid, times, 12 * np.log2(hz))
    return (end - start) / 24, contour - contour.mean()


def acoustic(work, rows, names):
    """Return two absolute errors per variant, weighted equally across phrases."""
    import numpy as np

    errors = {name: [] for name in names}
    for i, row in enumerate(rows):
        if row["split"] != "test":
            continue
        duration, contour = _measure(work / f"reference-{i}.f32")
        for name, values in errors.items():
            ms, curve = _measure(work / f"take-{i}-{name}.f32")
            values.append((abs(ms - duration), np.abs(curve - contour).mean()))
    result = {}
    for name, values in errors.items():
        if not values:
            raise ValueError("Expected test sentences")
        duration, pitch_error = np.mean(values, axis=0)
        result[name] = dict(duration_mae_ms=float(duration), pitch_mae_st=float(pitch_error))
    return result
