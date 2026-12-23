// Keep the score, excitation, full transfer strength and singing edges fixed.
// Compare the original vowel spectrum with two levels of speech contribution.
import { readFileSync } from "node:fs";
import { contextDimensions, frames, predictor } from "../contour.mjs";
import songProfile from "../song-profile.mjs";
import speechProfile from "../contour-profile.mjs";
import { plan, vowel } from "../plan.mjs";
import { render, rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { reconstruct } from "../trajectory.mjs";

const sung = predictor(songProfile);
const spoken = predictor(speechProfile);
const mixes = { song: 0, speechCore: 1, halfCore: 0.5 };
export const songNames = Object.keys(mixes);

export function songCases() {
  const lyrics = JSON.parse(readFileSync(new URL("lab-lyrics.json", import.meta.url)));
  const cases = [];
  for (const pitch of [53, 65]) {
    for (const ms of [270, 560]) {
      const d = ms / 1000;
      for (const text of lyrics) {
        const { line, guesses } = speech(text);
        if (guesses.length) throw Error("Missing lyric pronunciation");
        const score = line.flatMap(([, , ipa], j) => {
          const note = pitch + [0, 4, 2, 7, 5, 2, 4, 0][j % 8];
          return j === line.length - 1
            ? [[note, d, ipa], [note - 2, 0.7 * d, "-"]]
            : [[note, d, ipa]];
        });
        cases.push({ text, line: score, pitch, ms });
      }
    }
  }
  return cases;
}

function ease(x) {
  const u = Math.min(1, Math.max(0, x));
  return u * u * (3 - 2 * u);
}

const size = rate * 0.04;
// Each tie shares its vowel gain. Exclude the glides on either side of the
// note boundary when measuring power, pitch and adjacent changes in level.
export function nuclei(score) {
  const groups = new Map();
  for (const p of score.phones) {
    if (p.symbol in vowel)
      groups.set(p.group, { start: p.group.start, end: p.end, notes: [] });
  }
  for (const note of score.notes) {
    const group = groups.get(note.group);
    if (!group) throw Error("Expected vowel nuclei");
    const start = Math.ceil((note.start + 0.06) * rate);
    const end = Math.floor((Math.min(note.end, group.end) - 0.07) * rate);
    const windows = [];
    for (let i = start; i + size <= end; i += size / 2) windows.push(i);
    if (windows.length) group.notes.push({ pitch: note.pitch, windows });
  }
  return groups;
}

function energy(pcm, i) {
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

// Low-pass before decimating to 8 kHz. Search for periodicity independently
// of the score so an octave error can compete with the intended note.
const kernel = Float64Array.from({ length: 13 }, (_, i) =>
  (1 - Math.cos(Math.PI * i / 6)) / 12);
function fundamental(pcm, start, wave, corr) {
  let mean = 0;
  for (let i = 0; i < wave.length; i++) {
    let value = 0;
    for (let k = 0; k < kernel.length; k++)
      value += kernel[k] * pcm[start + 3 * i + k - 6];
    wave[i] = value;
    mean += value;
  }
  mean /= wave.length;
  for (let i = 0; i < wave.length; i++) wave[i] -= mean;
  for (let lag = 5; lag < corr.length; lag++) {
    let power = 0, cross = 0;
    for (let i = lag; i < wave.length; i++) {
      const a = wave[i], b = wave[i - lag];
      power += a * a + b * b;
      cross += a * b;
    }
    corr[lag] = 2 * cross / Math.max(power, 1e-12);
  }
  // Interpolate before ranking peaks. Prefer the shorter lag when two
  // periods yield nearly equal correlation, as in training/pitch.py.
  let best = -Infinity, hz = 0, peak = 0;
  for (let lag = 6; lag < corr.length - 1; lag++) {
    const a = corr[lag - 1], b = corr[lag], c = corr[lag + 1];
    if (!(b > a && b >= c)) continue;
    const shift = (c - a) / (2 * (2 * b - a - c));
    const f = 8000 / (lag + shift);
    if (f < 70 || f > 1200) continue;
    const height = b + 0.25 * shift * (c - a);
    const rank = height - 0.01 * Math.log2(lag);
    if (rank > best) {
      best = rank;
      peak = Math.min(1, height);
      hz = f;
    }
  }
  return { hz, peak };
}

export function songMetrics(line, pcm, groups = nuclei(plan(line))) {
  const wave = new Float64Array(size / 3), corr = new Float64Array(116);
  const errors = [];
  let frames = 0, pairs = 0, ripple = 0, power = 0, correlation = 0;
  for (const { notes } of groups.values()) {
    for (const { pitch, windows } of notes) {
      let last;
      for (const i of windows) {
        const e = energy(pcm, i);
        const db = 10 * Math.log10(Math.max(e / size, 1e-12));
        const { hz, peak } = fundamental(pcm, i, wave, corr);
        frames++;
        power += e;
        correlation += peak;
        if (last !== undefined) {
          ripple += Math.abs(db - last);
          pairs++;
        }
        last = db;
        if (peak >= 0.62 && db > -80)
          errors.push(Math.abs(1200 * Math.log2(hz / 440) - 100 * (pitch - 69)));
      }
    }
  }
  const voiced = errors.length;
  if (!voiced || !Number.isFinite(power)) throw Error("Missing sustained pitch");
  errors.sort((a, b) => a - b);
  return {
    frames, voiced, voicedFraction: voiced / frames,
    pitchMaeCents: errors.reduce((a, b) => a + b) / voiced,
    pitchMedianCents: (errors[(voiced - 1) >> 1] + errors[voiced >> 1]) / 2,
    octaveRate: errors.filter((e) => Math.abs(e - 1200) <= 100).length / voiced,
    grossRate: errors.filter((e) => e > 600).length / voiced,
    periodicity: correlation / frames,
    sustainDb: 10 * Math.log10(power / (frames * size)),
    rippleDb: pairs ? ripple / pairs : 0,
  };
}

function synthesize(line, names, measure) {
  const score = plan(line), groups = nuclei(score);
  const carrier = render(line);
  const count = Math.ceil(carrier.length / 240);
  let cursor = 0;
  const spectra = Array.from(frames(line, count, score.lead, score, 3), (x, i) => {
    const bands = sung(x);
    if (!x) return { bands };
    const t = i * 0.01;
    while (score.phones[cursor].end <= t) cursor++;
    const { start, end } = groups.get(score.phones[cursor].group);
    const core = ease((Math.min(t - start, end - t) - 0.03) / 0.06);
    return { bands, core, speech: core && spoken(x.subarray(0, contextDimensions)) };
  });
  const result = {};
  for (const name of names) {
    const targets = spectra.map(({ bands, core, speech }) => {
      const amount = core * mixes[name];
      if (!amount) return bands;
      return bands.map((db, k) => db + amount * (speech[k] - db));
    });
    const pcm = reconstruct(carrier, targets);
    if (name !== "song") match(groups, pcm, result.song.pcm);
    if (!pcm.every((x) => Math.abs(x) <= 1)) throw Error("Invalid singing render");
    result[name] = measure ? { pcm, metrics: songMetrics(line, pcm, groups) } : { pcm };
  }
  return result;
}

// Reproduce the experiment without fitting or running its pitch estimator.
// The first pass is the reference for matching sustained energy.
export function speechCore(line) {
  return synthesize(line, ["song", "speechCore"], false).speechCore.pcm;
}

export function singVariants(line) {
  return synthesize(line, songNames, true);
}
