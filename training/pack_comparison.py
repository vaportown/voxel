"""Package eight matched pairs for an offline listening round."""

from array import array
from base64 import b64encode
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
import wave


ROOT = Path(__file__).resolve().parents[1]
TRIALS = '<script id="trials" type="application/json">[]</script>'
MODULE = '<script type="module" src="./compare.mjs"></script>'
PEAK = int(0.97 * 32767)


def clip(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a local recording for {path.name}")
    raw = path.read_bytes()
    if not raw or len(raw) % 4:
        raise ValueError(f"Expected mono float32 PCM in {path.name}")
    samples = array("f")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    rms = math.sqrt(math.fsum(x * x for x in samples) / len(samples))
    if not math.isfinite(rms) or not rms:
        raise ValueError(f"Expected finite, audible samples in {path.name}")
    return samples, rms


def wav_uri(samples, gain):
    pcm = array("h", (round(x * gain) for x in samples))
    if sys.byteorder != "little":
        pcm.byteswap()
    buf = BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + b64encode(buf.getvalue()).decode("ascii")


def pack(work, rows, variant, experiment="delivery"):
    """Keep original manifest indices when subsampling the test split."""
    if not isinstance(variant, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", variant):
        raise ValueError("Expected a local variant name")
    chosen = [(i, row["text"]) for i, row in enumerate(rows) if row["split"] == "test"][::4]
    if len(chosen) != 8:
        raise ValueError("Expected eight comparison pairs")
    pairs = []
    for i, text in chosen:
        reference = clip(work / f"reference-{i}.f32")
        candidate = clip(work / f"take-{i}-{variant}.f32")
        # Equalize full-clip RMS with one gain per take. Keep the original
        # timing and leave headroom for the larger of the two crest factors.
        target = min(PEAK * rms / max(map(abs, x)) for x, rms in (reference, candidate))
        pairs.append({
            "text": text,
            "kokoro": wav_uri(reference[0], target / reference[1]),
            "voxel": wav_uri(candidate[0], target / candidate[1]),
        })

    return bundle(pairs, work / "comparison.html", experiment)


def bundle(pairs, destination, experiment):
    if experiment not in ("delivery", "clarity", "student"):
        raise ValueError("Unknown comparison experiment")
    template = (ROOT / "compare.html").read_text(encoding="utf-8")
    module = (ROOT / "compare.mjs").read_text(encoding="utf-8")
    if template.count(TRIALS) != 1 or template.count(MODULE) != 1:
        raise ValueError("Expected both comparison template scripts exactly once")
    # HTML recognizes closing script tags even inside JSON string literals.
    data = json.dumps(pairs, separators=(",", ":")).replace("<", r"\u003c")
    module = re.sub("</(?=script)", lambda _: r"<\/", module, flags=re.IGNORECASE)
    page = template.replace(TRIALS, TRIALS.replace("[]", data))
    page = page.replace(MODULE, '<script type="module">\n' + module + "\n</script>")
    page = page.replace('name="experiment" content=""', f'name="experiment" content="{experiment}"')
    destination.write_text(page, encoding="utf-8")
    return destination
