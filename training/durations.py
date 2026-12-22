"""Distill speech timing and vowel spectra. No teacher audio is exported."""
from pathlib import Path
import json
import sys
import subprocess
import numpy as np
from fit import HERE, RATE, check_split, fit, spectrum


def run(work):
    corpus = json.loads((HERE / "corpus.json").read_text())
    check_split(corpus)
    times = json.loads((work / "speech-times.json").read_text())

    def probe(mode):
        subprocess.run(["node", str(HERE / "utterances.mjs"), str(work), mode], check=True)
        return json.loads((work / "utterances.json").read_text())

    features = probe("features")
    train = [(x, np.diff(span)) for i, row in enumerate(corpus) if row["split"] == "train"
             for x, span in zip(features[i], times[i], strict=True)]
    keys = sorted({key for x, _ in train for key in x})
    x = np.array([[f.get(key, 0) for key in keys] for f, _ in train])
    y = np.stack([d for _, d in train])
    weights = np.linalg.solve(x.T @ x + 1.5*np.eye(len(keys)), x.T @ y)
    timing = dict(zip(keys, weights.round(6).tolist()))
    (work / "durations.json").write_text(json.dumps(timing, allow_nan=False))
    baseline = float(y.sum(axis=1).mean())
    errors = []

    def evaluate(mode):
        pairs = {}
        for row in probe(mode):
            index = row["index"]
            recording = np.load(work / f"{index}.npy", allow_pickle=False)
            rendered = np.fromfile(work / row["file"], dtype="<f4")
            split = corpus[index]["split"]
            for j, (target, pred) in enumerate(zip(times[index],row["spans"],strict=True)):
                start, a, b, end = target
                u, v, f, duration = pred
                if mode == 'dry' and split == "test":
                    errors.append([abs(end-start-baseline), abs(end-start-duration)])
                # The JS output has an integer number of PCM frames.
                # Compare the planned interval on that same sample grid.
                u, v = round(u * RATE) / RATE, round(v * RATE) / RATE
                residual = spectrum(recording,a,b) - spectrum(rendered,u,v)
                pairs[index,j] = (split,f,residual)
        return pairs

    dry = evaluate("dry")
    model = fit(dry)
    (work / "speech.json").write_text(json.dumps(model,allow_nan=False))
    report = {"timing_parameters": weights.size, "test_words":len(errors)}
    for key, value in zip(("mean_length_mae_ms","predicted_mae_ms"),np.mean(errors,axis=0)):
        report[key] = round(float(value)*1000,2)
    for label,pairs in [("dry",dry),("song_filter",evaluate("song")),("speech",evaluate("speech"))]:
        test = [abs(v) for split,_,v in pairs.values() if split=="test"]
        if len(test) != len(errors):
            raise ValueError("Test words changed")
        report[label+"_mae_db"] = round(float(np.mean(test)),4)
    data = json.dumps(report,indent=2,allow_nan=False)
    print(data)
    (work / "speech-metrics.json").write_text(data)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
