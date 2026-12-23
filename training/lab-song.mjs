// Keep the score, excitation, full transfer strength and singing edges fixed.
// Compare the original vowel spectrum with two levels of speech contribution.
import { readFileSync } from "node:fs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { createSynthesizer, energy, nuclei, size } from "../singing-core.mjs";
import english from "../english-singing.mjs";
export { nuclei };

const synthesize = createSynthesizer(english);
export const songNames = ["song", "speechCore", "halfCore"];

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

// Reproduce the experiment without running its pitch estimator.
export function speechCore(line) {
  return synthesize(line).speechCore;
}

export function singVariants(line) {
  const result = synthesize(line, {}, true);
  return Object.fromEntries(songNames.map(name => {
    const pcm = result[name];
    return [name, { pcm, metrics: songMetrics(line, pcm, result.groups) }];
  }));
}
