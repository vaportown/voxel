// Test whether periodicity just before a vowel affects the pitch path
// through its sustained core. All three settings leave that core intact.
import { plan, vowel } from "../plan.mjs";
import { rate } from "../singer.mjs";

export const entryFilters = {
  sonorant: { attack: false, amount: 1 },
  gentleEntry: { attack: true, amount: .5 },
  fullEntry: { attack: true, amount: 1 },
};

function* entries({ notes, phones }) {
  const pitch = new Map();
  for (const note of notes) if (!note.hold) pitch.set(note.group, note.pitch);
  for (let i = 1; i < phones.length; i++) {
    const p = phones[i - 1], v = phones[i];
    if (!p.linked || !p.voice || !"mnŋɹlwj".includes(p.symbol) || !(v.symbol in vowel)
        || p.group !== v.group || v.end - v.start < .01) continue;
    yield { start: p.start, boundary: v.start, end: Math.min(v.end, v.start + .03),
      pitch: pitch.get(v.group) };
  }
}

// Include lower notes in the diagnostic as untreated controls.
export function entryTimes(line) {
  return Array.from(entries(plan(line)), e => e.boundary + .01);
}

function fade(x) {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2 * u);
}

export function smoothEntry(line, pcm, cycles, { attack, amount }) {
  const score = plan(line);
  if (cycles.length !== pcm.length + 1 || pcm.length !== Math.round(score.seconds * rate))
    throw Error("Expected a matching score, audio, and oscillator clock");
  if (typeof attack !== "boolean" || ![.5, 1].includes(amount))
    throw Error("Expected an attack flag and half or full smoothing");
  const out = new Float32Array(pcm);
  // Sample i occurs at cycles[i + 1]. Interpolate the same phase on
  // either side without reading through a release, rest, or fricative.
  const position = (i, phase) =>
    i - 1 + (phase - cycles[i]) / (cycles[i + 1] - cycles[i]);
  function sample(at) {
    const j = Math.floor(at);
    return pcm[j] + (at - j) * (pcm[j + 1] - pcm[j]);
  }
  for (const { start, boundary, end, pitch } of entries(score)) {
    if (pitch < 65) continue;
    const first = Math.ceil(start * rate), last = Math.floor((attack ? end : boundary) * rate);
    let left = first + 1, right = left;
    const weights = new Float64Array(last - first);
    let a = 0, b = 0, c = 0, peak = 0;
    for (let i = first; i < last; i++) {
      const phase = cycles[i + 1];
      if (phase - 1 < cycles[first + 1] || phase + 1 > cycles[last]) continue;
      while (cycles[left + 1] < phase - 1) left++;
      while (cycles[right + 1] < phase + 1) right++;
      const lo = position(left, phase - 1), hi = position(right, phase + 1);
      const hz = 2 * rate / (hi - lo);
      const edge = Math.min(lo - first, last - 1 - hi);
      const w = fade(edge / (.006 * rate)) * fade((hz - 300) / 40);
      if (!w) continue;
      weights[i - first] = w;
      out[i] = pcm[i] + amount * .25 * (sample(lo) + sample(hi) - 2 * pcm[i]);
      // Match power after tapering. With base + gain * wet at each
      // sample, solve a * gain² + 2 * b * gain = c over this entry.
      const base = (1 - w) * pcm[i], wet = w * out[i];
      a += wet * wet;
      b += base * wet;
      c += pcm[i] ** 2 - base ** 2;
      peak = Math.max(peak, Math.abs(out[i]));
    }
    const gain = a ? Math.min(2, 1 / peak, (Math.sqrt(b * b + a * c) - b) / a) : 1;
    for (let i = first; i < last; i++) {
      const w = weights[i - first];
      if (w) out[i] = pcm[i] + w * (gain * out[i] - pcm[i]);
    }
  }
  return out;
}
