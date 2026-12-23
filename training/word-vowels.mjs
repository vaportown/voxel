// Restore the vowel-specific component of a smoothed spectrum. The learned
// direction excludes average level and tilt, so pitch and effort stay editable.
import { match } from "./shape-contrast.mjs";

export const vowels = {
  vv0: { target: 1, gain: .45 },
  vv1: { target: 1.35, gain: .75 },
  vv2: { extra: .20 },
  vv3: { extra: .45 },
};

const symbols = "aeiouɑæɒɔəɚɛɝɪʊʌ";
const axis = Float64Array.from({ length: 40 }, (_, k) => 2 * k / 39 - 1);
const dot = (a, b) => a.reduce((sum, value, k) => sum + value * b[k], 0);
const norm = dot(axis, axis);

export function profile(row) {
  const mean = row.reduce((s, db) => s + db, 0) / 40;
  const slope = dot(axis, row) / norm;
  const residual = Float64Array.from(row, (db, k) => db - mean - slope * axis[k]);
  return residual.map((_, k) => {
    const start = Math.max(0, k - 2), end = Math.min(40, k + 3);
    let sum = 0;
    for (let i = start; i < end; i++) sum += residual[i];
    return sum / (end - start);
  });
}

export function restoreVowels(inputs, rows, { center, shape }, { target, gain, extra }) {
  if (inputs.length !== rows.length) throw Error("Expected matching prediction frames");
  const cap = 4;
  return rows.map((row, i) => {
    const x = inputs[i];
    if (!x) return row;
    const symbol = symbols[x.indexOf(2, 80) - 81];
    const direction = shape[symbol];
    if (!direction) return row;
    // Fade in over the first 25 ms and out over the last 25 ms.
    const gate = Math.min(1, Math.min(x[202], x[203]) / .625);
    if (!(gate > 0)) return row;
    if (row?.length !== 40 || !row.every(v => v >= -110 && v <= 0))
      throw Error("Expected 40 active bands from -110 to 0 dB");
    let amount = extra;
    if (extra === undefined) {
      const current = profile(row);
      const strength = (dot(direction, current) - dot(direction, center)) / dot(direction, direction);
      amount = gain * Math.max(0, target - strength);
    }
    if (!amount) return row;
    const trial = Float64Array.from(row, (db, k) =>
      db + gate * Math.max(-cap, Math.min(cap, amount * direction[k])));
    return match(row, trial, cap);
  });
}
