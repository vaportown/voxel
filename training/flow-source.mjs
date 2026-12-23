// Replace the voiced carrier before projection. The oscillator still owns
// phase, vibrato, and jitter. The envelope predictor supplies resonances.
import { vowel } from "../plan.mjs";
import { rate } from "../singer.mjs";

// Times are fractions of a cycle. Peak is maximum airflow, close is the
// strongest negative derivative, and decay controls its return to zero.
const modal = { peak: .445, close: .62, decay: .035, air: .14 };
export const glottal = {
  fs0: { ...modal, sonorants: false },
  fs1: { ...modal, sonorants: true },
  fs2: { peak: .34, close: .50, decay: .015, air: .08, sonorants: true },
  fs3: { peak: .56, close: .73, decay: .06, air: .35, sonorants: true },
};

const size = 2048;
function cycle({ peak, close, decay, air }) {
  if (!(peak > 0 && peak < close && close < 1 && close < 1.5 * peak &&
        decay > 0 && decay < 1 && air >= 0 && air <= 1))
    throw Error("Invalid flow parameters");
  // Integrate a growing sinusoid for opening and a negative exponential
  // for closure. The derivatives meet at -1. Find the growth rate that
  // makes flow continuous there and returns it to zero at phase one.
  const w = Math.PI / peak, scale = -Math.sin(w * close);
  const r = Math.exp((close - 1) / decay);
  const tail = t => (decay * (Math.exp((close - t) / decay) - r) - (1 - t) * r) / (1 - r);
  const rise = (t, a) => (Math.exp(a * (t - close)) * (a * Math.sin(w*t) - w * Math.cos(w*t))
    + w * Math.exp(-a * close)) / ((a*a + w*w) * scale);
  let lo = 0, hi = 32;
  const join = tail(close);
  if (!(rise(close, lo) > join && rise(close, hi) < join)) throw Error("Cannot join flow phases");
  for (let i = 0; i < 40; i++) {
    const a = (lo + hi) / 2;
    if (rise(close, a) > join) lo = a;
    else hi = a;
  }
  const table = new Float64Array(size + 1);
  let power = 0;
  for (let i = 1; i <= size; i++) {
    const t = i / size;
    table[i] = t < close ? rise(t, lo) : tail(t);
    power += (table[i] - table[i - 1]) ** 2;
  }
  return { table, amplitude: rise(peak, lo), rms: Math.sqrt(power * size) };
}

function lookup(table, phase) {
  const x = (phase - Math.floor(phase)) * size;
  const j = Math.floor(x);
  return table[j] + (x - j) * (table[j + 1] - table[j]);
}

const fade = x => x * x * (3 - 2 * x);
const smooth = 1 - Math.exp(-1 / (.005 * rate));

export function flowCarrier({ carrier, noise, cycles, phones, pulseGain }, config) {
  const n = carrier.length;
  if (noise.length !== n || cycles.length !== n || (pulseGain && pulseGain.length !== n))
    throw Error("Expected one flow input per sample");
  const { table, amplitude, rms } = cycle(config);
  const out = new Float32Array(carrier);
  const selected = p => p?.voice > 0 && !p.burst &&
    (p.symbol in vowel || (config.sonorants && "mnŋɹlwj".includes(p.symbol)));
  for (let j = 0; j < phones.length; j++) {
    if (!selected(phones[j])) continue;
    const start = Math.max(0, Math.ceil(phones[j].start * rate));
    // A linked sequence of sonorants and vowels shares one excitation.
    while (phones[j].linked && selected(phones[j + 1]) &&
      Math.abs(phones[j].end - phones[j + 1].start) < 1e-8) j++;
    const end = Math.min(n, Math.ceil(phones[j].end * rate));
    if (end - start < 3) continue;
    // Follow the gross level of the original carrier with a two-sided
    // power smoother. Never read through a closure or across a rest.
    let power = 0;
    for (let i = end - 1; i >= start; i--) {
      power += smooth * (carrier[i] ** 2 - power);
      out[i] = power;
    }
    let prev = lookup(table, cycles[start]);
    for (let i = start; i < end; i++) {
      power += smooth * (out[i] - power);
      const x = Math.min(1, (i - start) / (.008 * rate), (end - 1 - i) / (.008 * rate));
      if (!x) {
        out[i] = carrier[i];
        continue;
      }
      const step = cycles[i] - cycles[i - 1];
      if (!(step > 0 && step < .5)) throw Error("Invalid voiced phase increment");
      // Take the mean derivative over the actual sample interval,
      // including samples that straddle a closure or a cycle wrap.
      const flow = lookup(table, cycles[i]);
      const periodic = (flow - prev) / (step * rms);
      const aspiration = config.air * (flow / amplitude) ** 2 * (noise[i] - .6 * noise[i - 1]);
      const value = Math.sqrt(power) * (periodic * (pulseGain?.[i] ?? 1) + aspiration / rms);
      if (!Number.isFinite(value)) throw Error("Invalid glottal sample");
      out[i] = carrier[i] + fade(x) * (Math.max(-1, Math.min(1, value)) - carrier[i]);
      prev = flow;
    }
  }
  return out;
}
