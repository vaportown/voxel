// Direct synthesis from 10 ms predictions. The dry waveform never enters the
// sum. Singer supplies the clock, cycle variation, and controls at each center.
import { color } from "../quality.mjs";
import { rate } from "../singer.mjs";

const tau = Math.PI * 2;
const hop = 240, bands = 40, top = 10000;
const mel = Math.log1p(top / 700) / (bands - 1);
const center = (i) => 700 * Math.expm1(i * mel);

// Phase scales the minimum-phase contribution. Crossover sets the frequency
// with equal harmonic and noise power on a neutral vowel. Detail controls
// local spectral contrast. Spread disperses upper harmonics in the cycle.
export const synths = {
  h0: { phase: 0, crossover: 4200, detail: 0, spread: 0 },
  h1: { phase: 0.8, crossover: 4200, detail: 0, spread: 0 },
  h2: { phase: 0.8, crossover: 6200, detail: 0, spread: 0 },
  h3: { phase: 0.8, crossover: 3000, detail: 0, spread: 0 },
  h4: { phase: 0.8, crossover: 4200, detail: 0.48, spread: 0 },
  h5: { phase: 0.45, crossover: 5200, detail: 0.26, spread: 1 },
};

// Sample the same triangular mel filters as trajectory.mjs. The area of a
// unit-amplitude sinusoid under its 30 ms Hann power spectrum is 50 Hz.
// Integrating a band's weight gives its contribution to squared amplitude.
const bins = [];
const area = new Float64Array(bands);
const binHz = rate / 1024;
for (let k = 0; k * binHz <= top; k++) {
  const x = Math.log1p(k * binHz / 700) / mel;
  const j = Math.floor(x), fraction = x - j;
  bins.push({ f: k * binHz, j, fraction });
  area[j] += (1 - fraction) * binHz / 50;
  area[j + 1] += fraction * binHz / 50;
}

// Integrate each log-magnitude basis function against cos(n*w) once.
// A tapered causal cepstrum produces smooth phase delays around formants.
// The final value extends to Nyquist. Constant gain contributes zero phase.
const cepstrum = Array.from({ length: 56 }, (_, q) => {
  const weights = new Float64Array(bands);
  const taper = 0.5 + 0.5 * Math.cos(Math.PI * (q + 1) / 57);
  for (let k = 0; k < 256; k++) {
    const w = Math.PI * (k + 0.5) / 256;
    const x = Math.min(39, Math.log1p(w * rate / tau / 700) / mel);
    const j = Math.min(38, Math.floor(x));
    const a = -Math.cos(w * (q + 1)) * taper * Math.LN10 / (10 * 256);
    weights[j] += (1 - (x - j)) * a;
    weights[j + 1] += (x - j) * a;
  }
  return weights;
});

function delay(c, f) {
  const w = tau * f / rate;
  const step = 2 * Math.cos(w);
  let a = 0, b = Math.sin(w), angle = 0;
  for (let i = 0; i < c.length; i++) {
    angle += c[i] * b;
    const next = step * b - a;
    a = b;
    b = next;
  }
  return angle;
}

// Two bandpass sections per independent white stream. Their extra stopband
// attenuation keeps strong sibilants out of the low bands. Normalize by the
// energy of the impulse response so each output has unit expected variance.
function filter(i) {
  const f = Math.max(32, center(i));
  const width = (center(i + 1) - center(i - 1)) * 0.72;
  const alpha = Math.tan(Math.PI * width / rate);
  const b = 2 * Math.cos(tau * f / rate) / (1 + alpha);
  const c = (alpha - 1) / (1 + alpha);
  const channel = { b, c, a1: 0, a2: 0, b1: 0, b2: 0 };
  let power = 0;
  for (let n = 0; n < 4096; n++) power += bandpass(channel, +(n === 0)) ** 2;
  return { ...channel, a1: 0, a2: 0, b1: 0, b2: 0, scale: Math.sqrt(3 / power) / 2147483648 };
}

function bandpass(n, x) {
  const a = x + n.a1;
  n.a1 = n.a2 + n.b * a;
  n.a2 = n.c * a - x;
  const y = a + n.b1;
  n.b1 = n.b2 + n.b * y;
  n.b2 = n.c * y - a;
  return y;
}

const filters = Array.from(area, (_, i) => filter(i));
function gains(db, hz, p, v, cfg) {
  const count = Math.ceil(top / hz);
  const cosine = new Float64Array(count + 1), sine = new Float64Array(count + 1);
  const noise = new Float64Array(bands);
  const levels = { count, cosine, sine, noise };
  if (!p) return levels;
  const voiced = p.voice > 0;
  const mixed = voiced && (p.noise || p.voice < 0.25);
  const cutoff = mixed ? 1100 : cfg.crossover * 2 ** (0.24 - v.breath);
  const periodic = mixed ? 0.91 : 1 - 0.045 * v.breath ** 2;
  const power = new Float64Array(bands);
  const envelope = new Float64Array(bands);
  for (let j = 0; j < bands; j++) {
    const f = center(j);
    const contrast = db[j] - 0.5 * (db[Math.max(0, j - 2)] + db[Math.min(39, j + 2)]);
    const detail = cfg.detail * Math.max(-6, Math.min(6, contrast)) * Math.min(1, f / 600);
    const level = envelope[j] = db[j] + detail;
    const energy = 10 ** (level / 10);
    const fraction = voiced ? periodic / (1 + (f / cutoff) ** 5) : 0;
    power[j] = fraction * energy;
    const roll = Math.min(1, f / 140, (11400 - f) / 2800);
    noise[j] = roll * Math.sqrt(0.5 * area[j] * energy * (1 - fraction));
  }
  if (!voiced) return levels;

  // Split each bin's power between its nearest partials. Power below the
  // first partial belongs to the fundamental, never a free oscillator.
  for (const { f, j, fraction } of bins) {
    const u = Math.max(1, f / hz), k = Math.floor(u);
    const value = (power[j] + fraction * (power[j + 1] - power[j])) * binHz / 50;
    cosine[k] += value * (1 - (u - k));
    if (k < count) cosine[k + 1] += value * (u - k);
  }
  const c = cfg.phase && cepstrum.map((weights) => {
    let sum = 0;
    for (let i = 0; i < bands; i++) sum += weights[i] * envelope[i];
    return sum;
  });
  for (let k = 1; k <= count; k++) {
    const f = k * hz;
    const phase = -2 * Math.atan(f / 500) + (c ? cfg.phase * delay(c, f) : 0)
      - cfg.spread * 0.055 * k * (k - 1);
    const amp = Math.sqrt(cosine[k]) * Math.max(0, Math.min(1, (10500 - f) / 2000));
    cosine[k] = amp * Math.cos(phase);
    sine[k] = amp * Math.sin(phase);
  }
  return levels;
}

export function synth(source, rows, settings) {
  if (source.position || rows.length !== Math.ceil(source.frames / hop))
    throw Error("Expected an unread Singer and one spectrum per 10 ms");
  const noise = filters.map((n, i) => ({
    ...n, seed: (source.rng ^ Math.imul(0x9e3779b9, i + 1)) || -1,
  }));
  const out = new Float32Array(source.frames);
  const phase = new Float32Array(source.frames), pulse = new Float32Array(source.frames);
  const shape = color(source);
  const original = source.excite;
  let hz, phone;
  source.excite = function () {
    phase[this.position] = tau * this.phase;
    pulse[this.position] = this.pulseGain * (1 + this.variation);
    if (this.position % hop === 0) {
      hz = this.inc * rate;
      phone = this.score.phones[this.pi];
    }
    return 0;
  };
  const frames = [];
  const scratch = new Float32Array(hop);
  try {
    for (const row of rows) {
      if (row?.length !== bands || !row.every(Number.isFinite))
        throw Error("Expected 40 finite band levels");
      const center = source.position;
      source.read(scratch);
      const target = row.every((x) => x <= -120) ? null : shape(Float32Array.from(row), center);
      frames.push(gains(target, hz, target && phone, source.controlsAt(center), settings));
    }
  } finally {
    source.excite = original;
  }
  frames.push(gains(null, hz, null));
  let peak = 0;
  for (let i = 0; i < rows.length; i++) {
    const a = frames[i], b = frames[i + 1];
    const count = Math.max(a.count, b.count);
    for (let n = i * hop; n < Math.min(out.length, (i + 1) * hop); n++) {
      const u = (n - i * hop) / Math.min(hop, out.length - i * hop);
      const dx = Math.cos(phase[n]), dy = Math.sin(phase[n]);
      // A rapid upward portamento can cross Nyquist before the next frame.
      const delta = phase[n] - (n ? phase[n - 1] : 0);
      const f0 = (delta < 0 ? delta + tau : delta) * rate / tau;
      let x = dx, y = dy, value = 0;
      for (let k = 1; k <= count; k++) {
        if (k * f0 >= 11500) break;
        const real = (1 - u) * (a.cosine[k] ?? 0) + u * (b.cosine[k] ?? 0);
        const imag = (1 - u) * (a.sine[k] ?? 0) + u * (b.sine[k] ?? 0);
        value += (x * real - y * imag) * Math.min(1, (11500 - k * f0) / 1000);
        const next = dx * x - dy * y;
        y = dy * x + dx * y;
        x = next;
      }
      value *= pulse[n];
      for (let j = 0; j < bands; j++) {
        const filter = noise[j];
        let r = filter.seed;
        r ^= r << 13;
        r ^= r >>> 17;
        filter.seed = r ^= r << 5;
        const sample = bandpass(filter, r * filter.scale);
        value += sample * ((1 - u) * a.noise[j] + u * b.noise[j]);
      }
      value *= Math.min(1, n / 72, (out.length - n - 1) / 72);
      peak = Math.max(peak, Math.abs(value));
      out[n] = value;
    }
  }
  if (peak > 0.97) {
    const gain = 0.97 / peak;
    for (let i = 0; i < out.length; i++) out[i] *= gain;
  }
  return out;
}
