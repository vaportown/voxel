"""Cross-check oscillator cycles and the acoustic pitch on fixed vowel windows."""
import json
import os
from pathlib import Path
import sys


def track(samples, centers):
    import numpy as np
    import parselmouth
    pitch = parselmouth.Sound(samples, sampling_frequency=24000).to_pitch_ac(
        time_step=.005, pitch_floor=75, pitch_ceiling=1200)
    indices = np.abs(pitch.xs()[:, None] - centers).argmin(axis=0)
    if np.max(np.abs(pitch.xs()[indices] - centers)) > .003:
        raise ValueError("No pitch frame near requested center")
    return pitch.selected_array["frequency"][indices]


def summarize(frequency, target):
    import numpy as np
    active = frequency > 0
    error = np.abs(1200 * np.log2(frequency[active] / target[active]))
    if not np.isfinite(error).all():
        raise ValueError("Missing pitch observations")
    return dict(frames=len(frequency), voiced=len(error), medianCents=float(np.median(error)) if len(error) else None,
                meanCents=float(np.mean(error)) if len(error) else None,
                gross=int(sum(error > 600)),
                octave=int(sum(abs(error - 1200) <= 100)))


def evaluate(folder):
    import numpy as np
    import parselmouth
    controls = {}
    for hz in (175, 350, 700):
        t = np.arange(12000) / 24000
        audio = .5 * np.sin(2*np.pi*hz*t) + .2 * np.sin(4*np.pi*hz*t)
        measured = track(audio, np.arange(.08, .43, .02))
        if not np.all(np.abs(measured - hz) < 2):
            raise ValueError("Independent octave control failed")
        controls[hz] = float(np.median(measured))
    rows = json.loads((folder / "windows.json").read_bytes())
    if len(rows) != 48:
        raise ValueError("Expected the matched singing grid")
    for row in rows:
        windows = row.pop("windows")
        centers, targets, osc = (np.array([w[k] for w in windows]) for k in ("time", "target", "hz"))
        tracks = {"oscillator": osc}
        for name in row.pop("names"):
            audio = np.fromfile(folder / f"{row['i']}-{name}.f32", dtype="<f4")
            tracks[name] = track(audio, centers)
        matched = np.all(np.stack(list(tracks.values())) > 0, axis=0)
        row["estimates"] = {k: summarize(v, targets) for k, v in tracks.items()}
        row["matched"] = {k: summarize(v[matched], targets[matched]) for k, v in tracks.items()}
        row["tracks"] = {k: v.tolist() for k, v in tracks.items()}
        row["targets"] = targets.tolist()
    return dict(commit=os.getenv("GITHUB_SHA"), praat=parselmouth.PRAAT_VERSION,
                controls=controls, rows=rows)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    (path / "pitch-check.json").write_text(json.dumps(evaluate(path), allow_nan=False, indent=2))
