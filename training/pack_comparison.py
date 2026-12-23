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


def matched(text, **files):
    # Preserve timing and leave headroom for the larger crest factor.
    takes = {name: clip(path) for name, path in files.items()}
    target = min(PEAK * rms / max(map(abs, x)) for x, rms in takes.values())
    return {"text": text, **{name: wav_uri(x, target / rms)
                             for name, (x, rms) in takes.items()}}


def pack(work, rows, variant, experiment="delivery"):
    """Keep original manifest indices when subsampling the test split."""
    if not isinstance(variant, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", variant):
        raise ValueError("Expected a local variant name")
    chosen = [(i, row["text"]) for i, row in enumerate(rows) if row["split"] == "test"][::4]
    if len(chosen) != 8:
        raise ValueError("Expected eight comparison pairs")
    pairs = [matched(text, kokoro=work / f"reference-{i}.f32",
                     voxel=work / f"take-{i}-{variant}.f32") for i, text in chosen]
    return bundle(pairs, work / "comparison.html", experiment)


def pack_contacts(work):
    # Earlier listening pages revealed every fourth prompt starting at zero.
    # Offset the stride by one to avoid repeating any of those prompts.
    texts = json.loads((work / "render96.json").read_text(encoding="utf-8"))
    if (not isinstance(texts, list) or len(texts) != 96
            or any(not isinstance(s, str) or not s.strip() for s in texts)):
        raise ValueError("Expected 96 sentences")
    pairs = [matched(texts[i], baseline=work / f"take-{i}-baseline.f32",
                     contacts=work / f"take-{i}-contacts.f32") for i in range(1, 96, 12)]
    return bundle(pairs, work / "contacts.html", "contacts")


def bundle(pairs, destination, experiment):
    if experiment not in ("delivery", "clarity", "student", "contacts"):
        raise ValueError("Unknown comparison experiment")
    expected = {"baseline", "contacts"} if experiment == "contacts" else {"kokoro", "voxel"}
    if any(not expected.issubset(pair) for pair in pairs):
        raise ValueError("Voice assignments disagree with the experiment")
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


if __name__ == "__main__":
    # Rebuild the blind page from the installed profiles. No teacher or
    # training dependencies are needed for this command.
    import argparse
    import subprocess
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    with TemporaryDirectory() as folder:
        subprocess.run(["node", ROOT / "training" / "contacts.mjs", folder, "listen"], check=True)
        page = pack_contacts(Path(folder))
        with args.out.open("xb") as output:
            output.write(page.read_bytes())
