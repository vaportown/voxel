// The trainer calls the same feature extractor as the audio engine.
// Include adjacent consonants, but never the word or its position in a song.
export function features(group, midi) {
  return {
    bias: 1,
    ["v:" + group.nucleus]: 1,
    ["l:" + (group.onset.at(-1) ?? "_")]: 0.5,
    ["r:" + (group.coda[0] ?? "_")]: 0.5,
    pitch: Math.max(-1, Math.min(1, (midi - 62) / 7)),
  };
}

const bands = 20,
  half = 30,
  taps = 40;
const clamp = (x, limit) => Math.max(-limit, Math.min(limit, x));

// A real cepstrum turns the estimated log spectrum into a causal
// minimum-phase filter. Leave the top 4 kHz flat and taper late taps.
function filter(model, note) {
  const db = new Float64Array(bands);
  for (const [key, value] of Object.entries(features(note.group, note.pitch))) {
    if (!Object.hasOwn(model.weights, key)) continue;
    const row = model.weights[key];
    for (let j = 0; j < bands; j++) db[j] += row[j] * value;
  }
  const cep = new Float64Array(half);
  for (let i = 0; i < half; i++) {
    for (let j = 0; j < bands; j++)
      cep[i] += clamp(db[j], 9) * Math.cos((Math.PI * i * (j + 0.5)) / half);
    cep[i] *= ((Math.LN10 / 20) * (i === 0 ? 1 : 2)) / half;
  }
  const h = new Float64Array(taps);
  h[0] = Math.exp(cep[0]);
  for (let i = 1; i < taps; i++) {
    for (let k = 1; k <= Math.min(i, half - 1); k++)
      h[i] += (k * cep[k] * h[i - k]) / i;
  }
  for (let i = half; i < taps; i++)
    h[i] *= 0.5 + 0.5 * Math.cos((Math.PI * (i - half)) / (taps - half));
  return h;
}

export class Envelope {
  ring = new Float64Array(taps);
  index = 0;
  wet = 0;
  inputPower = 0.001;
  outputPower = 0.001;
  constructor(model, notes) {
    if (
      model?.version !== 1 ||
      !model.weights ||
      !Object.hasOwn(model.weights, "bias") ||
      !Object.values(model.weights).every(
        (row) =>
          Array.isArray(row) &&
          row.length === bands &&
          Array.from(row).every((x) => Number.isFinite(x) && Math.abs(x) <= 100),
      )
    )
      throw Error("Invalid envelope weights");
    const cache = new Map();
    this.filters = notes.map((note) => {
      const key = JSON.stringify(features(note.group, note.pitch));
      if (!cache.has(key)) cache.set(key, filter(model, note));
      return cache.get(key);
    });
    this.h = this.previous = this.filters[0];
    this.fade = 1;
    this.amount = 0;
  }

  target(i, amount) {
    this.previous = this.h;
    this.h = this.filters[i];
    this.amount = amount;
    this.fade = this.h === this.previous ? 1 : 0;
  }

  apply(x) {
    let y = 0,
      j = this.index;
    this.ring[j] = x;
    this.index = (j + 1) % taps;
    this.fade = Math.min(1, this.fade + 1 / 60);
    for (let i = 0; i < taps; i++) {
      const a = this.previous[i];
      y += this.ring[j] * (a + this.fade * (this.h[i] - a));
      if (--j < 0) j = taps - 1;
    }
    // Preserve the score's dynamics. Bound the compensation during silence.
    this.inputPower += 0.002 * (x * x - this.inputPower);
    this.outputPower += 0.002 * (y * y - this.outputPower);
    y *= Math.sqrt((0.00001 + this.inputPower) / (0.00001 + this.outputPower));
    this.wet += 0.007 * (this.amount - this.wet);
    return this.wet === 0 ? x : x + this.wet * (y - x);
  }
}
