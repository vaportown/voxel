// Continue the following vowel's first two harmonics back into a voiced
// fricative after projection. Keep the turbulent high band of the fricative.
import { gestureMix } from "../contour.mjs";
import { vowel } from "../plan.mjs";
import { rate } from "../tract.mjs";

export const bars = {
  vb0: { level: .32, afterObstruent: false },
  vb1: { level: .60, afterObstruent: false },
  vb2: { level: .32, afterObstruent: true },
  vb3: { level: .60, afterObstruent: true },
};

const tau = 2 * Math.PI;
const ramp = x => {
  const u = Math.min(1, Math.max(0, x));
  return u * u * (3 - 2 * u);
};

// Symmetric 800 Hz low pass. Subtracting it leaves the jet in phase with
// the original signal. The kernel stays entirely inside the fricative.
const wing = Math.round(.0015 * rate);
const kernel = Float64Array.from({ length: wing + 1 }, (_, i) => {
  const x = tau * 800 * i / rate;
  return i ? Math.sin(x) / x * (.5 + .5 * Math.cos(Math.PI * i / wing)) : 1;
});
const norm = 2 * kernel.reduce((a, b) => a + b) - kernel[0];

function extend(pcm, cycles, begin, end, through, level) {
  // Demodulate the performed PCM using the oscillator clock. The two
  // complex coefficients carry the phase shifts introduced by the tract.
  let c1 = 0, s1 = 0, c2 = 0, s2 = 0;
  for (let i = end; i < through; i++) {
    const angle = tau * cycles[i];
    const w = 1 - Math.cos(tau * (i - end) / (through - end));
    const x = pcm[i] * w * 2 / (through - end);
    c1 += x * Math.cos(angle);
    s1 += x * Math.sin(angle);
    c2 += x * Math.cos(2 * angle);
    s2 += x * Math.sin(2 * angle);
  }
  // Attenuate H2 through the constriction. Avoid erasing stronger voicing
  // already present in the fricative or creating sound during silence.
  const delta = new Float64Array(end - begin - 2 * wing);
  let energy = 0, cross = 0, power = 0, gain = 1;
  for (let j = 0; j < delta.length; j++) {
    const i = begin + wing + j, angle = tau * cycles[i];
    const h1 = c1 * Math.cos(angle) + s1 * Math.sin(angle);
    const h2 = c2 * Math.cos(2 * angle) + s2 * Math.sin(2 * angle);
    let bass = pcm[i];
    for (let k = 1; k <= wing; k++) bass += kernel[k] * (pcm[i - k] + pcm[i + k]);
    bass /= norm;
    const w = ramp(j / (.010 * rate)) * ramp((delta.length - 1 - j) / (.006 * rate));
    energy += w * pcm[i] ** 2;
    const d = delta[j] = w * (level * (h1 + .5 * h2) - bass);
    if (!Number.isFinite(d)) return;
    cross += bass * d;
    power += d * d;
    // One headroom limit for the whole edit avoids clipping individual cycles.
    if (d) gain = Math.min(gain, .95 * (Math.sign(d) - pcm[i]) / d);
  }
  // Check the power change of the tapered, headroom-limited bass replacement.
  if (!(gain > 0 && energy > delta.length * 1e-10 && 2 * cross + gain * power > 0)) return;
  for (let j = 0; j < delta.length; j++) pcm[begin + wing + j] += gain * delta[j];
}

function linked(p, q) {
  return p?.linked && q && Math.abs(p.end - q.start) < 1e-7;
}

export function applyBar(pcm, cycles, phones, { level, afterObstruent }) {
  if (pcm.length !== cycles.length) throw Error("Expected matching PCM and oscillator clocks");
  if (!Number.isFinite(level) || level < 0 || level > 1) throw Error("Invalid voice bar level");
  const mix = gestureMix(phones);
  for (const [index, p] of phones.entries()) {
    if (!p.group?.speech || !"vzð".includes(p.symbol)) continue;
    const prev = phones[index - 1], next = phones[index + 1];
    if (!linked(p, next) || next.group !== p.group ||
        !(next.symbol in vowel || "ɹlwj".includes(next.symbol))) continue;
    if (afterObstruent && (!linked(prev, p) || !"ptkbdɡfvθðszʃʒ".includes(prev.symbol))) continue;
    const end = Math.ceil(p.end * rate);
    const begin = Math.max(0, Math.ceil(p.start * rate), end - .05 * rate);
    const through = Math.min(pcm.length, Math.ceil(next.end * rate), end + .03 * rate);
    if (end - begin < .015 * rate || through - end < .015 * rate ||
        !(cycles[through - 1] - cycles[end] >= 2)) continue;
    if (mix && (mix(begin) < 1 || mix(through - 1) < 1)) continue;
    extend(pcm, cycles, begin, end, through, level);
  }
  return pcm;
}
