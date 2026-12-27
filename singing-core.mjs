// Both spectral models use the same physical excitation, note clock,
// and phone boundaries.
import { contextDimensions, frames, predictor } from "./contour.mjs";
import { vowel } from "./plan.mjs";
import { Singer, rate } from "./singer.mjs";
import { reconstruct } from "./trajectory.mjs";

function ease(x) {
  const u = Math.min(1, Math.max(0, x));
  return u * u * (3 - 2 * u);
}

export const size = rate * 0.04;
// Each tie shares its vowel gain. Exclude the glides on either side of the
// note boundary when measuring power, pitch, and adjacent changes in level.
export function nuclei(score) {
  const groups = new Map();
  for (const p of score.phones) {
    if (p.symbol in vowel)
      groups.set(p.group, { start: p.group.start, end: p.end, notes: [] });
  }
  for (const note of score.notes) {
    const group = groups.get(note.group);
    if (!group) continue; // A syllabic consonant has no vowel to stabilize.
    const start = Math.ceil((Math.max(note.start, group.start) + 0.06) * rate);
    const end = Math.floor((Math.min(note.end, group.end) - 0.07) * rate);
    const windows = [];
    for (let i = start; i + size <= end; i += size / 2) windows.push(i);
    if (windows.length) group.notes.push({ pitch: note.pitch, windows });
  }
  return groups;
}

export function energy(pcm, i) {
  let sum = 0;
  for (let k = i; k < i + size; k++) sum += pcm[k] ** 2;
  return sum;
}

// Match the total power of the same 40 ms windows used below. One constant
// gain per nucleus preserves its internal dynamics. Limit boosts at headroom
// and taper the correction to unity between 30 and 60 ms from either edge.
function match(groups, pcm, reference) {
  for (const { start, end, notes } of groups.values()) {
    if (!notes.length) continue;
    let a = 0, b = 0, peak = 0;
    for (const { windows } of notes) {
      for (const i of windows) {
        a += energy(reference, i);
        b += energy(pcm, i);
      }
    }
    const first = Math.ceil(start * rate), last = Math.floor(end * rate);
    for (let i = first; i < last; i++) peak = Math.max(peak, Math.abs(pcm[i]));
    if (!a || !b) throw Error("Silent vowel");
    const gain = Math.min(1 / peak, Math.sqrt(a / b));
    for (let i = first; i < last; i++) {
      const distance = Math.min(i / rate - start, end - i / rate);
      pcm[i] *= 1 + (gain - 1) * ease((distance - 0.03) / 0.03);
    }
  }
}

// Record the unwrapped phase on the same pass as the audio. A second
// default singer would lose the caller's seed, lead, glides, and vibrato.
export function carrier(line, voice, maxSeconds = Infinity) {
  const singer = new Singer(line, voice);
  if (singer.spoken) throw Error("Expected a singing score");
  if (singer.frames > maxSeconds * rate)
    throw Error("Split studio singing into phrases of at most 30 seconds.");
  const cycles = new Float64Array(singer.frames + 1);
  // Reuse the singer's syllable clock for the noise layer. The curve
  // overrides the scalar, including during tied notes and pickups.
  const breathCurve = voice?.curves?.breath
    ? new Float64Array(Math.ceil(singer.frames / 240))
    : null;
  let previous = 0;
  singer.excite = function (output) {
    if (breathCurve && this.position % 240 === 0)
      breathCurve[this.position / 240] = this.current.breath;
    const delta = this.phase - previous;
    cycles[this.position + 1] = cycles[this.position] + (delta < 0 ? delta + 1 : delta);
    previous = this.phase;
    return output;
  };
  const pcm = new Float32Array(singer.frames);
  singer.read(pcm);
  return { pcm, cycles, score: singer.score, breathCurve };
}

// Compile both predictors once per voice. The research renderer also
// requests the intermediate spectra for its half-strength comparison.
export function createSynthesizer({ song, speech }) {
  if (song?.version !== 3 || speech?.version !== 2)
    throw Error("Expected a version 3 song model and a version 2 speech model");
  const sung = predictor(song), spoken = predictor(speech);
  return (line, voice, halfCore = false) => synthesize(line, voice, halfCore, sung, spoken);
}

// Start with the singing model for the consonants and vowel edges.
// Blend in the speech model inside each vowel. Its reference level
// comes from a separate reconstruction of the singing spectrum.
function synthesize(line, voice, halfCore, sung, spoken) {
  const { pcm: input, score, cycles } = carrier(line, voice);
  const groups = nuclei(score);
  const count = Math.ceil(input.length / 240);
  let cursor = 0;
  const spectra = Array.from(frames(line, count, score.lead, score, 3), (x, i) => {
    const bands = sung(x);
    if (!x) return { bands };
    const t = i * 0.01;
    while (score.phones[cursor].end <= t) cursor++;
    const group = groups.get(score.phones[cursor].group);
    if (!group) return { bands };
    const { start, end } = group;
    const core = ease((Math.min(t - start, end - t) - 0.03) / 0.06);
    return { bands, core, speech: core && spoken(x.subarray(0, contextDimensions)) };
  });
  const song = reconstruct(input, spectra.map(({ bands }) => bands));
  function blend(mix) {
    const targets = spectra.map(({ bands, core, speech }) => {
      const amount = core * mix;
      if (!amount) return bands;
      return bands.map((db, k) => db + amount * (speech[k] - db));
    });
    const pcm = reconstruct(input, targets);
    match(groups, pcm, song);
    if (!pcm.every(x => Math.abs(x) <= 1)) throw Error("Invalid singing render");
    return pcm;
  }
  const result = { song, speechCore: blend(1), groups, cycles };
  if (halfCore) result.halfCore = blend(0.5);
  return result;
}

// Match power across each sustained vowel, including its tied notes.
// Taper between 30 and 60 ms so the consonant edges remain unchanged.
function matchCorrection(pcm, out, group, first, last, peak) {
  const { start, end, notes } = group;
  let before = 0, after = 0;
  for (const { windows } of notes) {
    for (const at of windows) {
      for (let i = at; i < at + size; i++) {
        before += pcm[i] ** 2;
        after += out[i] ** 2;
      }
    }
  }
  if (!(after > 0 && before > 0)) throw Error("Missing vowel power");
  const gain = Math.min(1 / peak, Math.sqrt(before / after));
  for (let i = first; i < last; i++) {
    const distance = Math.min(i / rate - start, end - i / rate);
    out[i] = pcm[i] + ease((distance - 0.03) / 0.03) * (gain * out[i] - pcm[i]);
  }
}

// The narrow setting applies the correction below 2 kHz, tapering through
// the transition band of a centered 49-tap Hann-windowed sinc.
const kernel = Float64Array.from({ length: 49 }, (_, i) => {
  const t = i - 24;
  const sinc = t ? Math.sin(Math.PI * t / 6) / (Math.PI * t) : 1 / 6;
  return sinc * (0.5 + 0.5 * Math.cos(Math.PI * t / 24));
});
const norm = kernel.reduce((a, b) => a + b);

function interpolate(x, at) {
  const i = Math.floor(at);
  return x[i] + (at - i) * (x[i + 1] - x[i]);
}

// Find samples one measured oscillator cycle before and after each sample.
// The pointers only move forward, including during glides and vibrato.
export function correct(pcm, cycles, groups, name) {
  if (!["upper", "narrow", "thirds"].includes(name)) throw Error("Unknown correction");
  const out = pcm.slice(), change = new Float32Array(pcm.length);
  let left = 1, right = 1, early = 1, late = 1;
  for (const group of groups.values()) {
    if (!group.notes.length) continue;
    const { start, end } = group;
    const first = Math.ceil((start + 0.03) * rate), last = Math.floor((end - 0.03) * rate);
    for (let i = first; i < last; i++) {
      const phase = cycles[i + 1];
      while (cycles[left + 1] < phase - 1) left++;
      while (cycles[right + 1] < phase + 1) right++;
      const a = left - 1 + (phase - 1 - cycles[left]) / (cycles[left + 1] - cycles[left]);
      const b = right - 1 + (phase + 1 - cycles[right]) / (cycles[right + 1] - cycles[right]);
      const inner = interpolate(pcm, a) + interpolate(pcm, b) - 2 * pcm[i];
      if (name === "thirds") {
        // Convolving [1,2,1]/4 with [1,1,1]/3 gives [1,3,4,3,1]/12.
        // It preserves integer harmonics and rejects half and third offsets.
        while (cycles[early + 1] < phase - 2) early++;
        while (cycles[late + 1] < phase + 2) late++;
        const c = early - 1 + (phase - 2 - cycles[early]) / (cycles[early + 1] - cycles[early]);
        const d = late - 1 + (phase + 2 - cycles[late]) / (cycles[late + 1] - cycles[late]);
        const outer = interpolate(pcm, c) + interpolate(pcm, d) - 2 * pcm[i];
        change[i] = ease((2 * rate / (b - a) - 225) / 35) * (3 * inner + outer) / 12;
      } else {
        const gate = ease((2 * rate / (b - a) - 250) / 70);
        change[i] = 0.25 * gate * inner;
      }
    }
    let peak = 0;
    for (let i = first; i < last; i++) {
      let delta = change[i];
      if (name === "narrow") {
        delta = 0;
        for (let j = 0; j < kernel.length; j++) delta += kernel[j] * change[i + j - 24];
        delta /= norm;
      }
      out[i] += delta;
      peak = Math.max(peak, Math.abs(out[i]));
    }
    matchCorrection(pcm, out, group, first, last, peak);
  }
  return out;
}

export const lowNotch = Object.freeze({ harmonics: 3, halves: true });
export const fullDepth = Object.freeze({ ...lowNotch, lowDepth: 1 });

// Six oscillator cycles put integer harmonics, half offsets, and both
// third offsets in separate Fourier bins. Integrate in cycles so a glide
// keeps the same bins. Hann synthesis at a three-cycle hop sums to unity.
export function subtract(pcm, cycles, groups, { harmonics, halves, lowDepth = 0 }) {
  if (cycles.length !== pcm.length + 1) throw Error("Missing oscillator samples");
  const out = pcm.slice(), correction = new Float64Array(pcm.length);
  const bins = [];
  for (let k = 0; k < harmonics; k++) {
    bins.push(6*k + 2, 6*k + 4);
    if (halves) bins.push(6*k + 3);
  }
  for (const group of groups.values()) {
    if (!group.notes.length) continue;
    const { start, end } = group;
    const first = Math.ceil((start + .03) * rate), last = Math.floor((end - .03) * rate);
    let left = first, right = first;
    for (let origin = cycles[first]; origin + 6 <= cycles[last]; origin += 3) {
      while (cycles[left + 1] <= origin) left++;
      while (cycles[right] < origin + 6) right++;
      if (!lowDepth && 6 * rate / (right - left) < 250) continue;
      const x = new Float64Array(bins.length), y = new Float64Array(bins.length);
      for (let i = left; i < right; i++) {
        const width = Math.min(cycles[i+1], origin + 6) - Math.max(cycles[i], origin);
        const value = pcm[i] * width / 3;
        const angle = Math.PI / 3 * (cycles[i+1] - origin);
        for (let j = 0; j < bins.length; j++) {
          x[j] += value * Math.cos(bins[j] * angle);
          y[j] += value * Math.sin(bins[j] * angle);
        }
      }
      for (let i = left; i < right; i++) {
        const angle = Math.PI / 3 * Math.min(6, cycles[i+1] - origin);
        let residue = 0;
        for (let j = 0; j < bins.length; j++)
          residue += x[j] * Math.cos(bins[j] * angle) + y[j] * Math.sin(bins[j] * angle);
        correction[i] += .5 * (1 - Math.cos(angle)) * residue;
      }
    }
    let peak = 0;
    for (let i = first; i < last; i++) {
      const hz = (cycles[i+120] - cycles[i-120]) * rate / 240;
      // Raise the floor of the original fade while keeping full depth above 320 Hz.
      const depth = lowDepth + (1 - lowDepth) * ease((hz - 260) / 60);
      out[i] -= depth * correction[i];
      peak = Math.max(peak, Math.abs(out[i]));
    }
    matchCorrection(pcm, out, group, first, last, peak);
  }
  return out;
}
