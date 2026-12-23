// A table of learned changes relative to the vowel interior. The eight
// knots follow closure, release, and distance into the vowel respectively.
import { vowel } from "../plan.mjs";
import { rate } from "../tract.mjs";
import { match } from "./shape-contrast.mjs";

export const labial = {
  pv0: { pooled: true },
  pv1: { pooled: false },
  pv2: { pooled: false, level: true },
};
export const nuclei = ["i", "ɪ", "ɛ", "æ", "ɑ", "ɔ", "ʊ", "u", "ʌ", "ɝ", "eɪ", "oʊ", "aɪ", "aʊ", "ɔɪ"];
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

// Round to the rendered sample count before counting 10 ms hops.
export const frameCount = score => Math.ceil(Math.round(score.seconds * rate) / 240);

function segment(frames, p, start, count) {
  for (let i = Math.floor(100 * p.start); i < count && i * .01 < p.end; i++) {
    if (i * .01 < p.start) continue;
    const u = (i * .01 - p.start) / (p.end - p.start);
    frames.push({ i, k: start + clip(2 * u - .5, 0, 1) });
  }
}

export function transitions(score) {
  const events = [], count = frameCount(score);
  for (const [j, burst] of score.phones.entries()) {
    if (burst.symbol !== "p" || !burst.burst) continue;
    const p = score.phones[j - 1], g = burst.group;
    const onset = burst.start < g.start;
    const adjacent = score.phones[onset ? j + 1 : j - 2];
    if (!g.speech || !nuclei.includes(g.nucleus) || adjacent?.group !== g ||
        !Object.hasOwn(vowel, adjacent.symbol) || (onset ? g.onset : g.coda).length !== 1)
      continue;
    if (p.symbol !== "p" || p.burst || p.group !== g || p.end !== burst.start)
      throw Error("Missing /p/ closure");
    // Keep the two sides of a short vowel disjoint even in /pVp/.
    const end = g.finish - g.speech.coda;
    const span = Math.min(.045, (end - g.start) / 2);
    if (span < .015) continue;
    const frames = [];
    segment(frames, p, 0, count);
    segment(frames, burst, 2, count);
    const center = [];
    for (let i = Math.floor(100 * g.start); i < count && i * .01 < end; i++) {
      const t = i * .01;
      if (t < g.start) continue;
      const distance = onset ? t - g.start : end - t;
      if (distance < span) {
        const u = distance * .045 / span;
        const k = 4 + Math.max(0, u * 100 - .5);
        // A distance just below span can round up to the zero-weight endpoint.
        if (k < 8) frames.push({ i, k });
      } else if (distance < span + .02) center.push(i);
    }
    if (center.length) events.push({ side: onset ? "onset" : "coda", nucleus: g.nucleus, center, frames });
  }
  return events;
}

// Piecewise linear interpolation. Beyond the last knot taper to zero.
export function basis(k) {
  const a = Math.floor(k), u = k - a;
  return u && a < 7 ? [[a, 1-u], [a+1, u]] : [[a, 1-u]];
}

export function validateLabial(model) {
  if (model?.version !== 1) throw Error("Unknown labial model");
  for (const side of ["onset", "coda"]) {
    for (const key of ["pooled", ...nuclei]) {
      const knots = model[side]?.[key];
      if (!Array.isArray(knots) || knots.length !== 8 || !knots.every(row =>
        Array.isArray(row) && row.length === 41 && row.every(x => Number.isFinite(x) && Math.abs(x) <= 12)))
        throw Error("Expected eight bounded labial knots per vowel");
    }
  }
  return model;
}

export function applyLabial(events, rows, model, mode) {
  if (!events.length) return rows;
  const out = rows.slice();
  for (const { side, nucleus, frames } of events) {
    const knots = model[side][mode.pooled ? "pooled" : nucleus];
    for (const { i, k } of frames) {
      const row = rows[i];
      if (row?.length !== 40 || !row.every(v => v >= -110 && v <= 0) || out[i] !== row)
        throw Error("Expected disjoint labial frames with 40 active bands");
      const delta = new Float64Array(41);
      for (const [j, w] of basis(k))
        for (let b = 0; b <= 40; b++) delta[b] += w * knots[j][b];
      const shaped = Float64Array.from(row, (db, b) => db + clip(delta[b], -5, 5));
      const balanced = match(row, shaped, 5);
      const level = mode.level ? clip(delta[40], -3, 3) : 0;
      out[i] = level ? balanced.map(x => clip(x + level, -110, 0)) : balanced;
    }
  }
  return out;
}
