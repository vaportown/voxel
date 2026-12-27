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
