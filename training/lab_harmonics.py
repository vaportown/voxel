"""Compare two new harmonic corrections with the pinned level-matched takes."""
from hashlib import sha256
import os
from pathlib import Path
import sys

if __package__:
    from . import lab_energy, lab_pitch, rescore, tournament as t
else:
    import lab_energy
    import lab_pitch
    import rescore
    import tournament as t

PIN = "2eca77119fa450564c73fd39a9ed5d166d1ec5054686a110ffcc59db164c6978"
PAIRS = {"combSong": "song", "combSpeech": "speechCore"}


def compare(work):
    import numpy as np
    out = work / "out"
    if sha256((work / "prior/song.json").read_bytes()).hexdigest() != PIN:
        raise ValueError("Unexpected reference lyric report")
    original = t.load(work / "prior", "song")["rows"]
    t.quality96.prefetch(work)
    t.command("node", "lab-pitch.mjs", work, "comb")
    timings = t.load(work, "windows")
    pitch = lab_pitch.evaluate(work)
    for info, row, take in zip(timings, original, pitch["rows"], strict=True):
        if (any(row[k] != info[k] for k in ("text", "pitch", "ms")) or
                row["index"] != info["i"]):
            raise ValueError("Different lyric or score")
        for n in PAIRS.values():
            if any(abs(row["audio"][n][k] - value) > 1e-5 for k, value in info["metrics"][n].items()):
                raise ValueError("Different control audio measurements")
        take["energy"] = {}
        centers = np.array([w["time"] for w in info["windows"]])
        for name in info["names"]:
            audio = np.fromfile(work / f"{info['i']}-{name}.f32", dtype="<f4")
            take["energy"][name] = lab_energy.energy(audio, centers, np.array(take["tracks"]["oscillator"]))
        row["names"] = list(PAIRS)
    t.bench.save(out / "harmonic-pitch.json", pitch)
    t.bench.save(work / "comb.json", original)

    def decode(part):
        audio = {}
        for i in range(part, len(original), t.bench.PARTS):
            for name in PAIRS:
                (work / f"{i}-{name}.f32").replace(work / f"comb-{i}-{name}.f32")
            samples = (work / f"{i}-carrier.f32").stat().st_size // 4
            audio[i] = dict(samples=samples, metrics={n: timings[i]["metrics"][n] for n in PAIRS})
        t.bench.save(work / f"comb-{part}-audio.json", audio)
        t.command(sys.executable, "tournament.py", work, "decode", "comb", str(part))

    t.parallel(*[(decode, p) for p in range(t.bench.PARTS)])
    for p in range(t.bench.PARTS):
        for i, result in t.load(work, f"comb-{p}-heard").items():
            row = original[int(i)]
            row.pop("names")
            row["heard"].update(result["heard"])
            row["audio"].update(result["audio"])
    paired = {n: {e: rescore.compare(original, n, b, e) for e in t.bench.ENGINES} for n, b in PAIRS.items()}
    t.bench.save(out / "harmonics.json", dict(rows=original, scores=t.summarize(original), paired=paired,
                                             commit=os.getenv("GITHUB_SHA"), reference=PIN))


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve())
