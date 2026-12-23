// Isolated English stops adjacent to a full vowel. Retain the native phone
// clock, including the shorter release of voiced /b/.
import { vowel } from "../plan.mjs";
import { rate } from "../tract.mjs";
import { nuclei } from "./labial.mjs";

export const symbols = ["p", "b", "t", "k"];
export function stops(score) {
  const events = [];
  for (const [j, q] of score.phones.entries()) {
    if (!q.burst || !symbols.includes(q.symbol)) continue;
    const p = score.phones[j - 1], g = q.group;
    if (!g.speech || !nuclei.includes(g.nucleus)) continue;
    const onset = q.start < g.start;
    const adjacent = score.phones[onset ? j+1 : j-2];
    const end = g.finish - g.speech.coda;
    if ((onset ? g.onset : g.coda).length !== 1 || adjacent?.group !== g ||
        !Object.hasOwn(vowel, adjacent.symbol) || end - g.start < .030) continue;
    if (p.symbol !== q.symbol || p.group !== g || p.burst || p.end !== q.start)
      throw Error("Missing stop closure");
    events.push({ stop: q.symbol, side: onset ? "onset" : "coda", nucleus: g.nucleus,
      start: p.start, release: q.start, finish: q.end, vowelStart: g.start, vowelEnd: end });
  }
  return events;
}

export const wave = {
  sw0: { step: "first" },
  sw1: { step: "final" },
  sw2: { step: "final", stopOnly: true },
};
export const sides = ["onset", "coda"];
// A symmetric filter bank with unity reconstruction. Subtract neighboring
// low passes and leave the last band as the residual up to Nyquist.
const limits = [450, 950, 1600, 2500, 3800, 5500, 8000];
export const bands = limits.length + 1;
const radius = 36;
function lowPass(frequency) {
  const t = 2 * Math.PI * frequency / rate;
  const h = Float64Array.from({ length: radius+1 }, (_, i) => i
    ? Math.sin(i*t) / (i*Math.PI) * (.5 + .5*Math.cos(i*Math.PI/radius))
    : t / Math.PI);
  const scale = 2*h.reduce((a, b) => a+b) - h[0];
  return h.map(x => x / scale);
}
const kernels = limits.map(lowPass);
export function decompose(pcm, start, end) {
  const channels = Array.from({ length: bands }, () => new Float64Array(end-start));
  const sums = new Float64Array(radius+1);
  for (let i = start; i < end; i++) {
    sums[0] = pcm[i];
    for (let j = 1; j <= radius; j++) sums[j] = (pcm[i-j] ?? 0) + (pcm[i+j] ?? 0);
    let prev = 0;
    for (let b = 0; b < bands-1; b++) {
      const h = kernels[b];
      let y = 0;
      for (let j = 0; j <= radius; j++) y += h[j] * sums[j];
      channels[b][i-start] = y-prev;
      prev = y;
    }
    channels[bands-1][i-start] = sums[0]-prev;
  }
  return channels;
}

// Adjoint of decompose, restricted to the samples that can change. Each
// symmetric filter is its own transpose under zero padding.
export function adjoint(channels) {
  const x = channels.at(-1).slice();
  for (const [b, h] of kernels.entries()) {
    const a = channels[b], c = channels[b+1];
    for (let i = 0; i < x.length; i++) {
      let value = h[0] * (a[i]-c[i]);
      for (let j = 1; j <= radius; j++)
        value += h[j] * ((a[i-j] ?? 0) - (c[i-j] ?? 0) + (a[i+j] ?? 0) - (c[i+j] ?? 0));
      x[i] += value;
    }
  }
  return x;
}

// Follow the physical stop's clock. Each region has fixed parameter indices,
// even though the vowel precedes the closure in a coda. Leave the middle
// half of a short vowel free as an independent reference for level.
export const regions = ["closure", "release", "vowel"];
export const points = 10;
export const cap = k => k < 3 ? 5 : k < 7 ? 6 : 2;
export function boundaries(event, stopOnly = false) {
  const { start, release, finish, side, vowelStart, vowelEnd } = event;
  const span = Math.min(.024, (vowelEnd - vowelStart) / 4);
  const parts = [[start, release, 0, 3], [release, finish, 3, 4]];
  if (!stopOnly) {
    if (side === "onset") parts.push([finish, finish+span, 7, 3]);
    else parts.unshift([start-span, start, 7, 3]);
  }
  return parts;
}

export function validateWave(model) {
  if (model?.version !== 1) throw Error("Unknown stop waveform model");
  for (const side of sides) {
    for (const step of ["first", "final"]) {
      for (const symbol of symbols) {
        const curve = model[side]?.[step]?.[symbol];
        if (!Array.isArray(curve) || curve.length !== points || !curve.every((v, k) =>
          Array.isArray(v) && v.length === bands && v.every(x => Number.isFinite(x) && Math.abs(x) <= cap(k))))
          throw Error("Expected bounded stop waveform gains");
      }
    }
  }
  return model;
}

const logGain = Math.LN10 / 20;
export function prepareStop(pcm, event, stopOnly = false) {
  const parts = boundaries(event, stopOnly);
  const start = Math.max(0, Math.ceil(parts[0][0] * rate));
  const end = Math.min(pcm.length, Math.ceil(parts.at(-1)[1] * rate));
  if (end <= start) throw Error("Missing stop samples");
  const channels = decompose(pcm, start, end);
  const nodes = [];
  for (const [a, b, from, n] of parts)
    for (let j = 0; j < n; j++) nodes.push({ sample: rate*(a+(j+.5)*(b-a)/n), k: from+j });
  const left = new Uint8Array(end-start), right = left.slice(), mix = new Float64Array(end-start);
  const fade = mix.slice();
  let j = 0;
  for (let i = 0; i < end-start; i++) {
    const at = start+i;
    while (j+1 < nodes.length && nodes[j+1].sample <= at) j++;
    const a = nodes[j], b = nodes[j+1] ?? a;
    left[i] = a.k;
    right[i] = b.k;
    mix[i] = a === b ? 0 : Math.max(0, (at-a.sample)/(b.sample-a.sample));
    const x = Math.min(1, i/48, (end-start-1-i)/48);
    fade[i] = x*x*(3-2*x);
  }
  return { start, end, channels, left, right, mix, fade };
}

// This is the last operation on the projected, mixed waveform. Reuse the
// exact same operator for fitting, validation, and text synthesis.
export function renderStop(pcm, out, patch, curve) {
  const { start, end, channels, left, right, mix, fade } = patch;
  const gains = curve.map(row => row.map(x => Math.exp(x*logGain)-1));
  for (let i = 0; i < end-start; i++) {
    const a = gains[left[i]], b = gains[right[i]];
    let delta = 0;
    for (let j = 0; j < bands; j++)
      delta += channels[j][i] * (a[j] + mix[i]*(b[j]-a[j]));
    const x = pcm[start+i] + fade[i]*delta;
    out[start+i] = Math.max(-1, Math.min(1, x));
  }
}

export function backwardStop(patch, curve, out, gradient) {
  const { start, end, channels, left, right, mix, fade } = patch;
  const result = curve.map(row => row.map(() => 0));
  for (let i = 0; i < end-start; i++) {
    if (Math.abs(out[start+i]) >= 1) continue;
    const d = gradient[i]*fade[i];
    for (let b = 0; b < bands; b++) {
      const value = d * channels[b][i];
      result[left[i]][b] += value*(1-mix[i]);
      result[right[i]][b] += value*mix[i];
    }
  }
  return result.map((row, k) => row.map((x, b) => x * logGain * Math.exp(curve[k][b]*logGain)));
}

export function applyWave(pcm, events, model, mode) {
  if (!events.length) return pcm;
  const out = pcm.slice();
  let previous = 0;
  for (const event of events) {
    const patch = prepareStop(pcm, event, mode.stopOnly);
    if (patch.start < previous) throw Error("Overlapping stop corrections");
    renderStop(pcm, out, patch, model[event.side][mode.step][event.stop]);
    previous = patch.end;
  }
  return out;
}
