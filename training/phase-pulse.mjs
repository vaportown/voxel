// Compare carriers through the same three-pass projection. Unlike the direct
// oscillator bank these supply phase and periodicity, leaving band levels to
// the shared predictor and spectral filter.
import { gestureMix } from "../contour.mjs";
import { color } from "../quality.mjs";
import { rate } from "../singer.mjs";
import { SpectralStream } from "../trajectory.mjs";

const tau = 2 * Math.PI;
export const pulses = {
  p0: { harmonic: 0, open: 0.62, tail: 0.025, air: 0.05 },
  p1: { harmonic: 0, open: 0.72, tail: 0.048, air: 0.18 },
  p2: { harmonic: 0, open: 0.54, tail: 0.013, air: 0.02 },
  p3: { harmonic: 1, open: 0.62, tilt: 0.9, air: 0.05 },
  p4: { harmonic: 1, open: 0.62, tilt: 1.3, air: 0.15 },
  p5: { harmonic: 0.5, open: 0.62, tail: 0.025, tilt: 0.7, air: 0.07 },
};

// A Liljencrants-Fant style flow derivative. The open phase is an
// exponentially growing sinusoid. Choose its growth so that the integral
// cancels the exponential return exactly up to the bisection tolerance.
function cycle(source, cfg) {
  const { effort, breath } = source.current;
  const end = cfg.open - 0.1 * (effort - 0.56) + 0.06 * (breath - 0.24);
  if (cfg.harmonic === 1) return { end };
  const w = Math.PI / (0.78 * end);
  const peak = -Math.sin(w * end), cos = Math.cos(w * end);
  const beta = 1 / Math.max(cfg.tail, 1.2 * source.inc);
  const r = Math.exp(-beta * (1 - end));
  const area = peak * (1 / beta - (1 - end) * r / (1 - r));
  let low = -8, high = 32;
  for (let i = 0; i < 18; i++) {
    const a = (low + high) / 2;
    const integral = (w * (Math.exp(-a * end) - cos) - a * peak) / (a * a + w * w);
    if (integral > area) low = a;
    else high = a;
  }
  return { end, alpha: (low + high) / 2, w, peak, beta, r };
}

function derivative(phase, c) {
  const t = phase - c.end;
  return t < 0
    ? Math.exp(c.alpha * t) * Math.sin(c.w * phase) / c.peak
    : (c.r - Math.exp(-c.beta * t)) / (1 - c.r);
}

// Align negative peaks with the closure instant. Set a fixed phase lead
// for the low partials, so the source has a gradual rise and a rapid fall.
// The amplitude taper follows the instantaneous Nyquist limit on glides.
function partials(tilt) {
  const re = new Float64Array(161), im = new Float64Array(161);
  for (let k = 1; k < re.length; k++) {
    const phase = Math.atan(2 / k);
    const amplitude = -0.45 / k ** tilt;
    re[k] = amplitude * Math.cos(phase);
    im[k] = amplitude * Math.sin(phase);
  }
  return (phase, hz) => {
    const dx = Math.cos(tau * phase), dy = Math.sin(tau * phase);
    let x = dx, y = dy, value = 0;
    for (let k = 1; k < re.length && k * hz < 10800; k++) {
      const gain = Math.min(1, (10800 - k * hz) / 2400);
      value += gain * (x * re[k] - y * im[k]);
      const nx = dx * x - dy * y;
      y = dy * x + dx * y;
      x = nx;
    }
    return value;
  };
}

// Keep consonant noise independent of glottal aspiration. A single
// coarticulation span straddles each connected pair, including short stops.
function contact(p) {
  const buzz = !p.voice ? 0 : p.noise ? 0.56 : p.voice < 0.25 ? 0.78 : 1;
  const air = p.symbol === "h" ? 0.88 : p.aspirated ? 0.68 : 0;
  return { start: p.start, end: p.end, buzz, air, friction: p.noise ? 1 : 0 };
}

function carrier(phones, cfg) {
  const contacts = phones.map(contact);
  const edge = phones.map((p, i) => p.linked
    ? Math.min(0.012, 0.45 * (p.end - p.start), 0.45 * (phones[i + 1].end - p.end))
    : 0);
  const bank = cfg.harmonic && partials(cfg.tilt);
  let c, lastPhase = 0, priorAir = 0, low = 0, index = 0;
  return function (dry, _, white, flow) {
    const phase = this.phase;
    if (!c || phase < lastPhase) c = cycle(this, cfg);
    lastPhase = phase;
    // The glottal jet has little low-frequency energy and peaks when the
    // glottis is open. Use the Singer random stream without moving its clock.
    low += 0.32 * (white - low);
    const high = 0.65 * (white - low) + 0.35 * (white - priorAir);
    priorAir = white;
    const t = this.position / rate;
    while (index + 1 < contacts.length && t >= contacts[index].end) index++;
    const p = contacts[index];
    if (t < p.start || t >= p.end) return 0;
    let q = p, weight = 0;
    if (t - p.start < edge[index - 1]) {
      q = contacts[index - 1];
      weight = 0.5 * (1 - (t - p.start) / edge[index - 1]);
    } else if (p.end - t < edge[index]) {
      q = contacts[index + 1];
      weight = 0.5 * (1 - (p.end - t) / edge[index]);
    }
    weight *= weight * (3 - 2 * weight);
    const buzz = p.buzz + weight * (q.buzz - p.buzz);
    const air = p.air + weight * (q.air - p.air);
    const friction = p.friction + weight * (q.friction - p.friction);

    let tone = cfg.harmonic === 1 ? 0 : (1 - cfg.harmonic) * derivative(phase, c);
    if (bank) tone += cfg.harmonic * bank(phase - c.end, rate * this.inc * this.cycle);
    tone *= this.pulseGain * (1 + this.variation);
    const breath = this.current.breath;
    const aspiration = high * cfg.air * (breath / 0.24) ** 1.5 * (0.13 + flow);
    // Use the physical jet for place and release timing, including the
    // narrow bursts scheduled between control hops. Never feed it to vowels.
    const jet = friction * (dry + 0.013 * high);
    return jet + 0.24 * (buzz * (tone + aspiration) + air * (white - 0.45 * low));
  };
}

export function pulse(source, inputs, rows, cfg) {
  if (source.position || rows.length !== inputs.length ||
      rows.length !== Math.ceil(source.frames / 240))
    throw Error("Expected a fresh Singer and matching 10 ms frames");
  const { phones } = source.score;
  function* targets() {
    const shape = color(source);
    for (const [i, row] of rows.entries())
      yield inputs[i] ? shape(Float32Array.from(row), 240 * i) : row;
  }
  const original = source.excite;
  source.excite = carrier(phones, cfg);
  try {
    const stream = new SpectralStream(source, targets(), gestureMix(phones), true);
    const out = new Float32Array(stream.frames);
    stream.read(out);
    let peak = 0;
    for (const value of out) peak = Math.max(peak, Math.abs(value));
    if (peak > 0.98) {
      const scale = 0.98 / peak;
      for (let i = 0; i < out.length; i++) out[i] *= scale;
    }
    return out;
  } finally {
    source.excite = original;
  }
}
