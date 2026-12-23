// Keep rp2's pitch knots and frame energy. Vary only how much broad
// spectral shape comes from the second predictor, with and without uv2.
import { match } from "./shape-contrast.mjs";
import { swap } from "./shape-oracle.mjs";

export const smooth = {
  sm0: { pitch: "rp2", fraction: .5 },
  sm1: { pitch: "rp2", fraction: 1 },
  sm2: { pitch: "rp2", fraction: .5, unvoiced: 1 },
  sm3: { pitch: "rp2", fraction: 1, unvoiced: 1 },
};

const cap = 3;
const valid = row => row?.length === 40 && row.every(v => v >= -110 && v <= 0);

function adjust(row, other, fraction) {
  // Use the diagnostic's ratio of smoothed powers at the nominal pitch
  // from shape_broad.py. A zero final argument leaves pitch projection
  // to shape-source, where the programmed oscillator is available.
  const broad = swap(row, row, other, 175, 0).broad;
  const trial = Float64Array.from(row, (db, j) =>
    db + Math.max(-cap, Math.min(cap, fraction * (broad[j] - db))));
  return match(row, trial, cap);
}

export function correctBroad(rows, secondary, inputs, { fraction }) {
  if (rows.length !== inputs.length || secondary.length !== inputs.length)
    throw Error("Expected matching prediction frames");
  if (!Number.isFinite(fraction) || fraction < 0 || fraction > 1)
    throw Error("Expected a broad shape fraction between 0 and 1");
  return rows.map((row, i) => {
    if (!inputs[i]) return row;
    if (!valid(row) || !valid(secondary[i]))
      throw Error("Expected 40 active bands from -110 to 0 dB in both predictions");
    return fraction ? adjust(row, secondary[i], fraction) : row;
  });
}
