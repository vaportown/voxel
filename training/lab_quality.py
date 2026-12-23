"""Score saved speech after selection. UTMOS predicts ratings without a listener panel."""
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys

if __package__:
    from . import pitch, teacher
else:
    import pitch, teacher


REPO = "OpenVoiceOS-Model-Exports/utmos-onnx"
REVISION = "ff41b8f440cb12ecda18261f9ff7326d058275ce"
NAME = "utmos22_strong.onnx"
DIGEST = "ece7ddb0999d0f12ffe8d7586b3618b8b6fa89269b5152288e4440d686409f69"
SIZE = 411462406


def weights(work):
    path = teacher.asset(work / "utmos", NAME, repo=REPO, revision=REVISION,
                         pins={NAME: DIGEST}, max_bytes=SIZE)
    if Path(path).stat().st_size != SIZE:
        raise ValueError("Unexpected UTMOS size")
    return path


def predictor(work):
    import onnxruntime as ort
    path = weights(work)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])

    def score(wave):
        value = float(session.run(["mos"], {"wave": wave})[0].item())
        if not math.isfinite(value):
            raise ValueError("Nonfinite UTMOS output")
        return value
    return score


def wave16(pcm):
    """Match the ASR low-pass filter and 16 kHz grid without gain normalization."""
    import numpy as np
    if pcm.ndim != 1 or not np.isfinite(pcm).all() or not pcm.any() or len(pcm) < 2400:
        raise ValueError("Expected finite, non-silent mono speech")
    kernel = np.sinc(np.arange(-48, 49) * 2 / 3) * np.hanning(97)
    filtered = np.convolve(pcm, kernel / kernel.sum(), mode="same")
    wave = np.interp(np.arange(0, len(pcm), 1.5), np.arange(len(pcm)), filtered)
    return np.clip(wave, -1, 1).astype("float32")[None, :]


def dynamics(pcm):
    import numpy as np
    x = pcm.astype("float64")
    windows = np.lib.stride_tricks.sliding_window_view(x, 480)[::240]
    levels = 10 * np.log10(np.maximum(1e-12, np.mean(windows ** 2, axis=1)))
    active = levels >= levels.max() - 40
    indices = np.flatnonzero(active)
    interior = active[indices[0]:indices[-1] + 1]
    times, hz = pitch.track(x)
    notes = 12 * np.log2(hz / 440)
    steps = np.abs(np.diff(notes))[np.diff(times) < .015]

    def span(values):
        return float(np.percentile(values, 90) - np.percentile(values, 10))

    return dict(seconds=len(x) / 24000, peak=float(np.max(np.abs(x))),
                rmsDb=10 * math.log10(max(1e-12, np.mean(x * x))),
                nearClipFraction=float(np.mean(np.abs(x) >= .999)),
                maxSampleStep=float(np.max(np.abs(np.diff(x)))),
                levelSpanDb=span(levels[active]), interiorQuietFraction=float(1 - interior.mean()),
                voicedFrames=len(hz), pitchSpanSemitones=span(notes) if len(notes) >= 2 else None,
                pitchJumpFraction=float(np.mean(steps > 6)) if len(steps) else None)


def selected(rows):
    groups = json.loads(Path(__file__).with_name("lab-lines.json").read_bytes())
    prompts = {text: (target, i) for target, texts in groups.items() for i, text in enumerate(texts)}
    if len(rows) != 48 or len({r["text"] for r in rows} & prompts.keys()) != 48:
        raise ValueError("Expected each of the 48 final prompts once")
    names = list(rows[0]["heard"])
    if (not {"base", "teacher", "classic", "incumbent"} <= set(names)
            or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in names)):
        raise ValueError("Missing or invalid voice")
    for i, row in enumerate(rows):
        target, position = prompts[row["text"]]
        if set(row["heard"]) != set(names) or row.get("target", target) != target:
            raise ValueError("Mismatched final comparison")
        if position < 2:
            yield i, row["text"], target, names


def evaluate(work, rows, score):
    import numpy as np
    results = []
    for index, text, target, names in selected(rows):
        voices = {}
        for name in names:
            path = work / f"fresh-{index}-{name}.f32"
            if path.stat().st_size % 4 or path.stat().st_size > 4 * 24000 * 30:
                raise ValueError("Invalid float32 speech length")
            pcm = np.fromfile(path, dtype="<f4")
            wave = wave16(pcm)
            voices[name] = dict(utmos=score(wave), **dynamics(pcm))
            if name == "teacher":
                # Use a matched 0 dB signal-to-noise ratio before clipping.
                noise = np.random.default_rng(421 + index).standard_normal(wave.shape)
                noise *= np.sqrt(np.mean(wave ** 2) / np.mean(noise ** 2))
                noisy = np.clip(wave + noise, -1, 1).astype("float32")
                checks = dict(repeat=score(wave), degraded=score(noisy))
        results.append(dict(index=index, text=text, target=target, voices=voices, calibration=checks))
    if len(results) != 24:
        raise ValueError("Expected 24 paired quality observations")
    summary = {}
    for name in results[0]["voices"]:
        measures = [r["voices"][name] for r in results]
        summary[name] = {}
        for metric in measures[0]:
            values = [m[metric] for m in measures if m[metric] is not None]
            summary[name][metric] = fmean(values) if values else None
    original = [r["voices"]["teacher"]["utmos"] for r in results]
    repeats = [r["calibration"]["repeat"] for r in results]
    degraded = [r["calibration"]["degraded"] for r in results]
    calibration = dict(teacher=fmean(original), repeat=fmean(repeats), degraded=fmean(degraded),
                       maxRepeatDifference=max(abs(a-b) for a, b in zip(original, repeats)),
                       degradedLower=sum(a > b for a, b in zip(original, degraded)),
                       noise="White Gaussian noise at 0 dB SNR before clipping, seed 421 + row index")
    return dict(model=dict(repo=REPO, revision=REVISION, sha256=DIGEST),
                sentences=len(results), summary=summary, calibration=calibration, rows=results,
                limits=[
                    "UTMOS predicts speech quality. It cannot establish listener preference or emotional intent.",
                    "Means weight each clip equally and omit undefined pitch statistics.",
                    "Spans cover the 10th to 90th percentiles. Quiet frames fall over 40 dB below peak frame RMS.",
                    "Pitch jumps exceed six semitones per adjacent voiced hop. Tracking errors can cause jumps.",
                    "Large sample steps can also arise from fricatives. These measurements do not diagnose glitches.",
                ])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    output = root / "out"
    rows = json.loads((output / "final.json").read_bytes())["rows"]
    report = evaluate(root, rows, predictor(root))
    (output / "quality.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print(report["summary"], report["calibration"], flush=True)
