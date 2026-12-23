// Keep the four conditions on the same oscillator, score and full-strength
// envelope transfer. In particular, omit the speech renderer's dry sustain
// blend. Only the source of each predicted band changes between conditions.
import { readFileSync } from "node:fs";
import { contextDimensions, frames, predictor } from "../contour.mjs";
import speechProfile from "../contour-profile.mjs";
import songProfile from "../song-profile.mjs";
import { plan, vowel } from "../plan.mjs";
import { Singer, rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { SpectralStream } from "../trajectory.mjs";

export const singingNames = ["speech", "song", "speechEdges", "songEdges"];
const spoken = predictor(speechProfile);
const sung = predictor(songProfile);

// Repeat the four scores per sentence from training/song.mjs, in its order.
export function singingCases() {
  const rows = JSON.parse(readFileSync(new URL("novel.json", import.meta.url)));
  const cases = [];
  for (const pitch of [53, 65]) {
    for (const ms of [270, 560]) {
      const d = ms / 1000;
      for (const { text } of rows) {
        const { line, guesses } = speech(text);
        if (guesses.length) throw Error("Expected known pronunciations");
        const score = line.flatMap(([, , ipa], j) => {
          const note = pitch + [0, 4, 2, 7, 5, 2, 4, 0][j % 8];
          return j === line.length - 1
            ? [[note, d, ipa], [note - 2, d * 0.7, "-"]]
            : [[note, d, ipa]];
        });
        cases.push({ text, pitch, ms, line: score });
      }
    }
  }
  return cases;
}

// Diphthongs and ties have one continuous nucleus.
function vowelEnds(phones) {
  const ends = new Map();
  for (const p of phones)
    if (p.symbol in vowel) ends.set(p.group, p.end);
  return ends;
}

function* envelopes(line, source, name) {
  const { score } = source;
  const ends = vowelEnds(score.phones);
  const count = Math.ceil(source.frames / 240);
  let cursor = 0, frame = 0;
  for (const x of frames(line, count, score.lead, score, 3)) {
    const t = frame++ * 0.01;
    if (!x) {
      yield sung(null);
      continue;
    }
    while (score.phones[cursor].end <= t) cursor++;
    const g = score.phones[cursor].group;
    // Keep the nearest 30 ms with the consonants. Ease to the vowel model
    // over the next 60 ms. Short vowels may never reach the full core mix.
    const distance = Math.min(t - g.start, ends.get(g) - t);
    const u = Math.min(1, Math.max(0, (distance - 0.03) / 0.06));
    const core = u * u * (3 - 2 * u);
    const mix = name === "song" ? 1 : name === "speech" ? 0
      : name === "speechEdges" ? core : 1 - core;
    if (mix === 1) {
      yield sung(x);
      continue;
    }
    const bands = spoken(x.subarray(0, contextDimensions));
    if (mix > 0) {
      const other = sung(x);
      for (let b = 0; b < bands.length; b++)
        bands[b] += mix * (other[b] - bands[b]);
    }
    yield bands;
  }
}

export function singCase(line, name) {
  if (!singingNames.includes(name)) throw Error("Unknown singing condition");
  const source = new Singer(line);
  const stream = new SpectralStream(source, envelopes(line, source, name));
  const pcm = new Float32Array(source.frames);
  stream.read(pcm);
  if (!pcm.every((v) => Math.abs(v) <= 1) || !pcm.some((v) => Math.abs(v) > 0.01))
    throw Error("Invalid singing output");
  return pcm;
}

// Score-guided local pitch, not an independent octave detector. Compare a
// fixed span at each lag within two semitones of the note. Interpolate the
// correlation peak to reduce bias from integer periods in the high register.
function pitchAt(pcm, at, size, period) {
  const lo = Math.ceil(period / 2 ** (2 / 12));
  const hi = Math.floor(period * 2 ** (2 / 12));
  const correlation = (lag) => {
    let aa = 0, bb = 0, ab = 0;
    for (let i = at; i < at + size - hi; i++) {
      const a = pcm[i], b = pcm[i + lag];
      aa += a * a;
      bb += b * b;
      ab += a * b;
    }
    return ab / Math.sqrt(aa * bb || 1);
  };
  let best = -Infinity, lag = lo;
  for (let k = lo; k <= hi; k++) {
    const score = correlation(k);
    if (score > best) {
      lag = k;
      best = score;
    }
  }
  if (lag > lo && lag < hi) {
    const left = correlation(lag - 1), right = correlation(lag + 1);
    const curvature = 2 * best - left - right;
    if (curvature > 0) lag += 0.5 * (right - left) / curvature;
  }
  return [Math.abs(1200 * Math.log2(period / lag)), best];
}

export function sungMetrics(line, pcm) {
  const score = plan(line);
  if (pcm.length !== Math.round(score.seconds * rate))
    throw Error("Mismatched singing duration");
  const ends = vowelEnds(score.phones);
  const size = rate * 0.04;
  let frames = 0, pairs = 0, pitch = 0, correlation = 0, level = 0, ripple = 0;
  for (const note of score.notes) {
    const period = rate / (440 * 2 ** ((note.pitch - 69) / 12));
    // Trim note transitions and stop before any coda or next pickup.
    const start = Math.ceil((note.start + 0.05) * rate);
    const end = Math.floor((Math.min(note.end, ends.get(note.group)) - 0.07) * rate);
    let last;
    for (let i = start; i + size <= end; i += size / 2) {
      let power = 0;
      for (let j = i; j < i + size; j++) power += pcm[j] ** 2;
      const db = 10 * Math.log10(Math.max(1e-12, power / size));
      const [error, peak] = pitchAt(pcm, i, size, period);
      frames++;
      pitch += error;
      correlation += peak;
      level += db;
      if (last !== undefined) {
        ripple += Math.abs(db - last);
        pairs++;
      }
      last = db;
    }
  }
  if (!frames || !Number.isFinite(pitch + correlation + level))
    throw Error("Expected a finite sustained vowel");
  return {
    frames,
    pitchMaeCents: pitch / frames,
    periodicity: correlation / frames,
    sustainDb: level / frames,
    rippleDb: pairs ? ripple / pairs : 0,
  };
}
