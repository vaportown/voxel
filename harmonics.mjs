// A 10 ms control frame holds F0 (Hz), 24 harmonic RMS amplitudes, then
// 19 RMS levels for the noise bands. Oscillator phases never come from audio.
import { rate } from "./tract.mjs";

const edges = [
  90, 225, 370, 535, 730, 980, 1260, 1560, 1880, 2270, 2690, 3180, 3720, 4350,
  5150, 6100, 7200, 8500, 10000, 11750,
];
const count = 24,
  hop = rate / 100,
  tau = Math.PI * 2;
export const width = count + edges.length;
export const centers = edges.slice(1).map((hi, i) => Math.sqrt(hi * edges[i]));
const bands = edges.slice(1).map((hi, i) => {
  const lo = edges[i],
    w = (tau * Math.sqrt(hi * lo)) / rate;
  const alpha = (Math.sin(w) * (hi - lo)) / (2 * Math.sqrt(lo * hi));
  const b = alpha / (1 + alpha);
  // A constant-peak bandpass driven by white noise has power gain b.
  return {
    gain: Math.sqrt(3 * b),
    // Two identical sections have power gain b * (1 + b) / 2.
    numerator: b,
    normalize: Math.sqrt(2 / (1 + b)),
    a: (2 * Math.cos(w)) / (1 + alpha),
    c: 2 * b - 1,
  };
});

export function singHarmonics(frames, length, seed = 1, { focusedNoise = false } = {}) {
  if (typeof focusedNoise !== "boolean") throw Error("Choose a noise filter.");
  if (
    !Number.isSafeInteger(length) ||
    length < 1 ||
    length > 30 * rate ||
    !Number.isSafeInteger(seed) ||
    !(frames instanceof Float32Array) ||
    frames.length !== (Math.ceil(length / hop) + 1) * width
  )
    throw Error(
      "Provide 10 ms controls and a final frame for up to 30 seconds.",
    );
  for (let i = 0; i < frames.length; i++) {
    const v = frames[i];
    if (!(i % width ? v >= 0 && v <= 1 : v >= 40 && v <= 1800))
      throw Error("Check pitch and amplitude controls.");
  }
  const pcm = new Float32Array(length);
  const level = new Float64Array(width),
    step = new Float64Array(width);
  const cos = new Float64Array(count),
    sin = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const phase = -0.22 * (i + 1) * i;
    cos[i] = Math.SQRT2 * Math.cos(phase);
    sin[i] = Math.SQRT2 * Math.sin(phase);
  }
  const air = bands.map((b) => ({
    ...b, x: 0, xx: 0, y: 0, yy: 0, z: 0, zz: 0,
  }));
  let angle = 0;
  for (let start = 0, f = 0; start < length; start += hop, f += width) {
    for (let k = 0; k < width; k++) {
      level[k] = frames[f + k];
      step[k] = (frames[f + k + width] - level[k]) / hop;
    }
    const end = Math.min(length, start + hop);
    for (let i = start; i < end; i++) {
      const hz = level[0];
      angle += (tau * hz) / rate;
      if (angle >= tau) angle -= tau;
      level[0] += step[0];
      const c = Math.cos(angle),
        s = Math.sin(angle);
      let u = c,
        v = s,
        tone = 0;
      for (let j = 0; j < count; j++) {
        // Fade each partial at its instantaneous frequency. Testing only the
        // frame endpoints would fold a fast bend back below Nyquist.
        const fade = Math.max(0, Math.min(1, (11750 - (j + 1) * hz) / 850));
        tone += fade * level[j + 1] * (cos[j] * v + sin[j] * u);
        level[j + 1] += step[j + 1];
        const next = c * u - s * v;
        v = s * u + c * v;
        u = next;
      }
      let noise = 0;
      for (let j = 0; j < air.length; j++) {
        const b = air[j],
          k = j + count + 1;
        seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
        const x = seed / 2147483648;
        const y = b.gain * (x - b.xx) + b.a * b.y + b.c * b.yy;
        // Measured bands can contain breath above a voiced vowel. Use a
        // second bandpass to keep its skirts out of the lower formants.
        let filtered = y;
        if (focusedNoise) {
          const z = b.numerator * (y - b.yy) + b.a * b.z + b.c * b.zz;
          b.zz = b.z;
          b.z = z;
          filtered = z * b.normalize;
        }
        b.xx = b.x;
        b.x = x;
        b.yy = b.y;
        b.y = y;
        noise += filtered * level[k];
        level[k] += step[k];
      }
      const sample =
        (tone + noise) * Math.min(1, i / 120, (length - 1 - i) / 190);
      pcm[i] =
        Math.abs(sample) <= 0.85
          ? sample
          : Math.sign(sample) *
            (0.85 + 0.15 * Math.tanh((Math.abs(sample) - 0.85) / 0.15));
    }
  }
  return pcm;
}

// A second control format tracks off-grid partials (such as a second
// singer or the tail of a previous note) instead of turning them into
// breath. Each 5 ms row holds 20 [Hz, RMS] pairs and the 19 noise bands.
export const partials = 20;
export const spectrumWidth = 2 * partials + bands.length;
const tableSize = 4096, mask = tableSize - 1;
const cycle = Float32Array.from(
  { length: tableSize + 1 },
  (_, i) => Math.SQRT2 * Math.sin((tau * i) / tableSize),
);

// Fourth-order Butterworth bandpass for uniform excitation in [-1, 1].
// Prewarp both edges so the top bands keep their width near Nyquist.
// The numerator is (1 - z^-2)^2. Normalize by integrated squared
// gain and the 1/3 variance of the input to get unit output RMS.
export function noiseFilter(lower, upper) {
  if (!Number.isFinite(lower) || !Number.isFinite(upper) ||
      lower < 10 || upper > rate / 2 - 10 || upper - lower < 10)
    throw Error("Choose a noise band at least 10 Hz wide between 10 and 11990 Hz.");
  const lo = lower * Math.PI / rate, hi = upper * Math.PI / rate;
  const u = Math.tan(lo), v = Math.tan(hi), w = Math.tan(hi - lo);
  const a = Math.SQRT2 * (v - u), b = u * u + v * v, c = a * u * v, d = (u * v) ** 2;
  const power = w * (w + Math.SQRT1_2) / (1 + Math.SQRT2 * w + w * w);
  const den = 1 + a + b + c + d;
  const A = (4 + 2 * a - 2 * c - 4 * d) / den, B = (-6 + 2 * b - 6 * d) / den;
  const C = (4 - 2 * a + 2 * c - 4 * d) / den, D = (-1 + a - b + c - d) / den;
  const gain = Math.sqrt(3 / power) * (v - u) ** 2 / den;
  // Transposed direct form II needs four delays per independent field.
  let p = 0, q = 0, r = 0, s = 0;
  return sample => {
    const x = gain * sample, y = p + x;
    p = A * y + q;
    q = B * y + r - 2 * x;
    r = C * y + s;
    s = D * y + x;
    return y;
  };
}

export function singSpectrum(frames, length, seed = 1, { matchedNoise = false } = {}) {
  if (typeof matchedNoise !== "boolean") throw Error("Choose a noise filter.");
  const stride = spectrumWidth, span = hop / 2;
  if (
    !Number.isSafeInteger(length) || length < 1 || length > 30 * rate ||
    !Number.isSafeInteger(seed) || !(frames instanceof Float32Array) ||
    frames.length !== (Math.ceil(length / span) + 1) * stride
  ) throw Error("Provide 5 ms controls and a final frame for up to 30 seconds.");
  for (let i = 0; i < frames.length; i++) {
    const j = i % stride, hz = j < 2 * partials && j % 2 === 0;
    if (!(frames[i] >= 0 && frames[i] <= (hz ? 48000 : 1)))
      throw Error("Check partial frequency and level.");
  }
  const pcm = new Float32Array(length);
  const phase = Float64Array.from({ length: partials },
    (_, j) => (tableSize * (j + 1) * 0.61803398875) % tableSize);
  const air = bands.map(b => ({ ...b, x: 0, xx: 0, y: 0, yy: 0, z: 0, zz: 0 }));
  const filters = matchedNoise && bands.map((_, j) => {
    // Leave a short transition on each side where neighboring bands overlap.
    const lo = edges[j], hi = edges[j + 1], inset = (hi - lo) / 16;
    return noiseFilter(lo + inset, hi - inset);
  });
  for (let start = 0, f = 0; start < length; start += span, f += stride) {
    const end = Math.min(length, start + span);
    for (let j = 0; j < partials; j++) {
      const k = f + 2 * j;
      const a = frames[k + 1], b = frames[k + stride + 1];
      if (!a && !b) continue;
      // An inactive slot has no pitch. Hold the live frequency across its
      // fade. Two unrelated peaks sharing a slot must not make a chirp.
      const left = frames[a ? k : k + stride], right = frames[b ? k + stride : k];
      const split = Math.abs(right - left) > 60 + 0.045 * Math.max(left, right);
      let p = phase[j];
      for (let i = start; i < end; i++) {
        const t = (i - start) / span;
        const hz = split ? (t < 0.5 ? left : right) : left + (right - left) * t;
        const gain = split ? (t < 0.5 ? a * (1 - 2 * t) : b * (2 * t - 1)) : a + (b - a) * t;
        const fade = Math.max(0, Math.min(1, (11750 - hz) / 850, (hz - 24) / 30));
        const q = p | 0;
        pcm[i] += fade * gain * (cycle[q] + (cycle[q + 1] - cycle[q]) * (p - q));
        p += hz * (tableSize / rate);
        if (p >= tableSize) p %= tableSize;
      }
      phase[j] = p;
    }
    // Use independent excitation in each band. Two matched sections keep
    // short releases bright without spreading hiss across vowel formants.
    for (let j = 0; j < air.length; j++) {
      const b = air[j], k = f + 2 * partials + j;
      const step = (frames[k + stride] - frames[k]) / span;
      let level = frames[k];
      if (filters) {
        const filter = filters[j];
        for (let i = start; i < end; i++, level += step) {
          seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
          pcm[i] += level * filter(seed / 2147483648);
        }
        continue;
      }
      for (let i = start; i < end; i++, level += step) {
        seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
        const x = seed / 2147483648;
        const y = b.gain * (x - b.xx) + b.a * b.y + b.c * b.yy;
        const z = b.numerator * (y - b.yy) + b.a * b.z + b.c * b.zz;
        b.xx = b.x; b.x = x; b.yy = b.y; b.y = y; b.zz = b.z; b.z = z;
        pcm[i] += level * z * b.normalize;
      }
    }
    for (let i = start; i < end; i++) {
      const sample = pcm[i] * Math.min(1, i / 83, (length - 1 - i) / 130);
      pcm[i] = Math.abs(sample) <= 0.85 ? sample :
        Math.sign(sample) * (0.85 + 0.15 * Math.tanh((Math.abs(sample) - 0.85) / 0.15));
    }
  }
  return pcm;
}
