// Offline contrasts on the same physical source and projection as voice.mjs.
import { frames, gestureMix, predictor } from "../contour.mjs";
import { color, excitation } from "../quality.mjs";
import { Singer } from "../singer.mjs";
import { SpectralStream } from "../trajectory.mjs";

const shifts = { early10: -1, early20: -2, late10: 1, late20: 2 };
export const physicalNames = Object.freeze([
  ...Object.keys(shifts), "shutLow", "shutHigh", "onsetEarly", "onsetLate",
]);

// Warp around the first frame of a gesture. Pin the ends of the window
// and shorten the shift when a cluster leaves too few frames. Normalize
// each band in linear power, so the contrast changes timing, not dose.
function shift(rows, start, pivot, end, delta, bands) {
  const to = Math.max(start, Math.min(end - 1, pivot + delta));
  if (pivot < start || pivot >= end || pivot === to) return;
  const warped = new Float64Array(end - start);
  for (let b = 0; b < bands; b++) {
    let before = 0, after = 0;
    for (let i = start; i < end; i++) {
      const anchor = i < to ? start - 1 : end;
      const u = pivot + ((i - to) * (pivot - anchor)) / (to - anchor);
      const x = Math.max(start, Math.min(end - 1, u));
      const lo = Math.floor(x);
      const y = rows[lo][b] + (x - lo) * (rows[Math.ceil(x)][b] - rows[lo][b]);
      warped[i - start] = y;
      before += 10 ** (rows[i][b] / 10);
      after += 10 ** (y / 10);
    }
    const gain = 10 * Math.log10(before / after);
    for (let i = start; i < end; i++) rows[i][b] = warped[i - start] + gain;
  }
}

// Match the comparisons in contour.frames even at floating-point boundaries.
function first(t) {
  const i = Math.round(t * 100);
  return i * 0.01 < t ? i + 1 : i;
}

const lowBands = 8; // Mel centers from 0 to 442 Hz.
export function perturb(rows, phones, name) {
  if (!physicalNames.includes(name)) throw Error("Unknown physical contrast");
  for (const [i, p] of phones.entries()) {
    if (!p.burst || !"ptk".includes(p.symbol)) continue;
    const start = first(phones[i - 1].start);
    const release = first(p.start);
    const end = Math.min(rows.length, first(p.end));
    if (Object.hasOwn(shifts, name)) {
      shift(rows, start, release, end, shifts[name], 40);
    } else if (name === "shutLow" || name === "shutHigh") {
      for (let k = start; k < release; k++)
        for (let b = 0; b < lowBands; b++)
          rows[k][b] += name === "shutLow" ? -6 : 6;
    } else if (p.aspirated) {
      const last = Math.min(rows.length, end + 4, first(phones[i + 1].end));
      shift(rows, release, end, last, name === "onsetEarly" ? -1 : 1, lowBands);
    }
  }
}

const groups = ["cores", "edges", "other", "stops", "stops"];
export function replaceBands(rows, name, oracle) {
  const except = name.startsWith("except");
  const group = except ? name.slice(6) : name;
  if (name !== "all" && !groups.includes(group))
    throw Error("Unknown envelope contrast");
  if (!(oracle instanceof Map) || !oracle.size)
    throw Error("Expected aligned teacher frames");
  function weight({ kind }) {
    if (!Number.isInteger(kind) || !groups[kind]) throw Error("Invalid frame group");
    return Number(name === "all" || (groups[kind] === group) !== except);
  }
  for (const [frame, row] of oracle) {
    const bands = rows[frame - 1];
    if (!Number.isInteger(frame) || !bands || bands[0] === -120 ||
        row.bands?.length !== 40 || !row.bands.every(Number.isFinite))
      throw Error("Invalid teacher frame");
    // Smooth the binary mask across one hop. Extend the endpoint value
    // at a gap so the full oracle uses every cached frame at full strength.
    const mix = (weight(oracle.get(frame - 1) ?? row) + 2 * weight(row) +
      weight(oracle.get(frame + 1) ?? row)) / 4;
    for (let b = 0; b < 40; b++)
      bands[b] = (1 - mix) * bands[b] + mix * row.bands[b];
  }
}

const predictors = new WeakMap();
export function speakCase(line, profile, name, oracle, voice = {}) {
  const source = new Singer(line, voice);
  if (!source.spoken) throw Error("Expected a speech score");
  source.excite = excitation(0);
  const score = source.score;
  if (!predictors.has(profile)) predictors.set(profile, predictor(profile));
  const features = frames(line, Math.ceil(source.frames / 240), score.lead, score, profile.version);
  const predict = predictors.get(profile);
  const active = [];
  const rows = Array.from(features, (x) => {
    active.push(x !== null);
    return predict(x);
  });
  if (physicalNames.includes(name)) perturb(rows, score.phones, name);
  else if (name !== "base") replaceBands(rows, name, oracle);

  // Read the live controls after the stream has pulled the dry samples.
  function* targets() {
    const shape = color(source);
    for (const [i, row] of rows.entries())
      yield active[i] ? shape(row, i * 240) : row;
  }
  const stream = new SpectralStream(source, targets(), gestureMix(score.phones), true);
  const out = new Float32Array(stream.frames);
  stream.read(out);
  return out;
}
