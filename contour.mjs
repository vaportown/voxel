// Predict the spectral envelope from the same timed phones used by the
// oscillator. No recording, word ID, or teacher feature enters inference.
import { plan } from "./plan.mjs";
import { reconstruct } from "./trajectory.mjs";
const alphabet = [..."aeiouɑæɒɔəɚɛɝɪʊʌbdfhɡjklmnŋpɹstvwzðʃʒθ"];
const width = alphabet.length + 2;
const offsets = [-0.06, -0.025, 0, 0.025, 0.06];
const extra = 10;
export const dimensions = offsets.length * width + extra;

export function* frames(line, count, lead = 0.2, score = plan(line, lead)) {
  const { phones } = score;
  const cursor = offsets.map(() => 0);
  for (let frame = 0; frame < count; frame++) {
    const t = frame * 0.01;
    const x = new Float32Array(dimensions);
    let current;
    for (const [j, offset] of offsets.entries()) {
      const time = t + offset;
      while (cursor[j] < phones.length && phones[cursor[j]].end <= time)
        cursor[j]++;
      const p = phones[cursor[j]];
      const active = p && time >= p.start;
      const index = active
        ? p.burst
          ? width - 1
          : alphabet.indexOf(p.symbol) + 1
        : 0;
      x[j * width + index] = j === 2 ? 2 : 1;
      if (active && j === 2) current = p;
    }
    if (!current) {
      yield null;
      continue;
    }
    const { start, end, group: g, burst, voice } = current;
    const u = (t - start) / (end - start);
    x.set(
      [
        u,
        1 - u,
        Math.min(1, (t - start) / 0.04),
        Math.min(1, (end - t) / 0.04),
        Math.min(2, (end - start) / 0.1),
        +!!burst,
        voice,
        g.speech.gain,
        +g.attack,
        +g.release,
      ],
      dimensions - extra,
    );
    yield x;
  }
}

export function predictor(model) {
  if (
    model?.version !== 1 ||
    !Array.isArray(model.layers) ||
    model.layers.length !== 3
  )
    throw Error("Expected a three-layer speech model");
  let input = dimensions;
  const layers = model.layers.map(({ w, b, s }, i) => {
    if (
      !Array.isArray(b) ||
      !b.length ||
      b.length > 128 ||
      (i === 2 && b.length !== 40) ||
      !b.every((x) => Number.isFinite(x) && Math.abs(x) < 100) ||
      !Array.isArray(w) ||
      w.length !== input * b.length ||
      !w.every((x) => Number.isInteger(x) && Math.abs(x) <= 127) ||
      !Number.isFinite(s) ||
      s <= 0 ||
      s > 1
    )
      throw Error("Invalid speech model weights");
    input = b.length;
    return { weights: Float32Array.from(w, (x) => x * s), bias: b };
  });
  return (features) => {
    if (features === null) return new Float32Array(40).fill(-120);
    let x = features;
    for (const [layer, { weights, bias }] of layers.entries()) {
      const y = new Float32Array(bias.length);
      let k = 0;
      for (let j = 0; j < y.length; j++) {
        let value = bias[j];
        for (let i = 0; i < x.length; i++) value += weights[k++] * x[i];
        y[j] =
          layer === 2
            ? Math.min(0, Math.max(-110, value * 20 - 60))
            : value / (1 + Math.exp(-value));
      }
      x = y;
    }
    return x;
  };
}

export function shapeSpeech(line, pcm, model, amount = 1, lead = 0.2) {
  const predict = predictor(model);
  const spectra = Array.from(
    frames(line, Math.ceil(pcm.length / 240), lead),
    predict,
  );
  return reconstruct(pcm, spectra, amount);
}
