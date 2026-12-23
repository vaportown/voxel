// Separate a stop release from a following sibilant after projection.
// Compare three independent changes, with the unmodified take as control.
import { gestureMix } from "../contour.mjs";
import { vowel } from "../plan.mjs";
import { rate } from "../tract.mjs";

export const jets = {
  jt0: { dip: true, timing: false, level: false },
  jt1: { dip: false, timing: true, level: false },
  jt2: { dip: false, timing: false, level: true },
  jt3: { dip: true, timing: true, level: false },
  jt4: { dip: true, timing: false, level: true },
  jt5: { dip: false, timing: true, level: true },
  jt6: { dip: true, timing: true, level: true },
};

const ramp = x => {
  const u = Math.min(1, Math.max(0, x));
  return u * u * (3 - 2 * u);
};

// Symmetric high pass at 3.2 kHz. Preserve the low-frequency voicing cues
// and the phase of the stop release. Keep every tap inside the pair.
const wing = Math.round(.001 * rate);
const kernel = Float64Array.from({ length: wing + 1 }, (_, i) => {
  const x = 2 * Math.PI * 3200 * i / rate;
  return i ? Math.sin(x) / x * (.5 + .5 * Math.cos(Math.PI * i / wing)) : 1;
});
const norm = 2 * kernel.reduce((a, b) => a + b) - kernel[0];

function reshape(x, join, direction, { dip, timing, level }) {
  const left = Math.min(.014 * rate, .7 * join);
  const right = Math.min(.018 * rate, .35 * (x.length - join));
  const dry = new Float64Array(x.length), jet = new Float64Array(x.length);
  let a = 0, b = 0, c = 0;
  for (let i = wing; i < x.length - wing; i++) {
    let low = x[i];
    for (let k = 1; k <= wing; k++) low += kernel[k] * (x[i - k] + x[i + k]);
    const high = x[i] - low / norm;
    // The dip spans the join, leaving the start of the burst untouched.
    const t = i - join;
    const depth = dip ? .85 * ramp(1 - Math.abs(t) / (t < 0 ? left : right)) : 0;
    // Fade in and out inside the fricative. Move its turbulence toward
    // the vowel for /s/ and toward the release for /z/.
    const mask = ramp((t - wing) / (.005 * rate)) * ramp((x.length - wing - 1 - i) / (.005 * rate));
    const tilt = timing && mask ? 2 ** (direction * (2 * t / (x.length - join) - 1)) : 1;
    const part = high * (1 - depth) * mask;
    dry[i] = x[i] - depth * high - part;
    jet[i] = part * tilt;
    a += jet[i] ** 2;
    b += dry[i] * jet[i];
    c += x[i] ** 2 - dry[i] ** 2;
  }
  // Restore the pair's total power using only the interior turbulence.
  // The level test then applies +4 dB to /s/ and -4 dB to /z/.
  if (!(a > 1e-12 && c > 0)) return;
  const gain = (Math.sqrt(b * b + a * c) - b) / a;
  if (!(gain >= .2 && gain <= 4)) return;
  const scale = level ? gain * 10 ** (direction * 4 / 20) : gain;
  for (let i = wing; i < x.length - wing; i++) {
    dry[i] += scale * jet[i];
    if (!(Math.abs(dry[i]) < 1)) return;
  }
  x.set(dry.subarray(wing, x.length - wing), wing);
}

const linked = (p, q) => p?.linked && q && Math.abs(p.end - q.start) < 1e-7;

export function applyJet(pcm, cycles, phones, config) {
  if (pcm.length !== cycles.length) throw Error("Expected one clock sample per PCM sample");
  if (![config.dip, config.timing, config.level].every(v => typeof v === "boolean"))
    throw Error("Expected three sibilant controls");
  if (!(config.dip || config.timing || config.level)) return pcm;
  const mix = gestureMix(phones);
  for (const [i, p] of phones.entries()) {
    if (!p.group?.speech || (p.symbol !== "s" && p.symbol !== "z")) continue;
    const prev = phones[i - 1], next = phones[i + 1];
    if (!linked(prev, p) || !prev.burst || !prev.damped || prev.group === p.group ||
        !linked(p, next) || next.group !== p.group || !(next.symbol in vowel)) continue;
    const start = Math.ceil(prev.start * rate), join = Math.ceil(p.start * rate);
    const end = Math.ceil(p.end * rate);
    if (start < 0 || end > pcm.length || join - start < .005 * rate || end - join < .018 * rate) continue;
    if (mix && (mix(start) < 1 || mix(end - 1) < 1)) continue;
    reshape(pcm.subarray(start, end), join - start, p.symbol === "s" ? 1 : -1, config);
  }
  return pcm;
}
