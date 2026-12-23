"""Export four Voxel takes at their evaluation levels from one speech worker."""
import json
from pathlib import Path
import sys
import wave

from . import nuclei, protect, resynthesis


def export(work, out, parts):
    import numpy as np

    if parts not in (1, 2):
        raise ValueError("Expected one or two workers")
    # Part zero gets these rows in both the single and split run.
    rows = json.loads((work / "fresh.json").read_bytes())
    if rows == nuclei.sentences("fieldnuclei")[::parts]:
        voices = nuclei.NAMES[:-1]
    elif rows == protect.sentences("fieldprotect")[::parts]:
        voices = protect.NAMES[:-1]
    elif rows == resynthesis.sentences("rebuild")[::parts]:
        voices = ("sm2", "fd1", "vc0", "vc1")
    else:
        raise ValueError("Unexpected speech panel")
    indices = [i // parts for i in (0, 2, 24, 26)]
    out.mkdir()
    sizes = {}
    for name in voices:
        with wave.open(str(out / (name + ".wav")), "wb") as dest:
            dest.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            for i in indices:
                pcm = np.fromfile(work / f"fresh-{i}-{name}.f32", dtype="<f4")
                if (not len(pcm) or not np.isfinite(pcm).all() or not 0 < np.abs(pcm).max() <= 1
                        or sizes.setdefault(i, len(pcm)) != len(pcm)):
                    raise ValueError("Invalid Voxel recording")
                if i != indices[0]:
                    dest.writeframes(bytes(6000 * 2))
                dest.writeframes(np.rint(pcm * 32767).astype("<i2").tobytes())
    (out / "clips.json").write_text(json.dumps([
        dict(text=rows[i]["text"], samples=sizes[i], index=i*parts) for i in indices], indent=2) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
