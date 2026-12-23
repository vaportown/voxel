// Increase spectral and temporal contrast in the predicted log powers.
// The cap applies to the final change, including the power correction.
import { power } from "./phase-blend.mjs";

export const clarity = {
  y0: { band: .35, motion: 1.05, cap: 6 },
  y1: { band: .70, motion: .70, cap: 6 },
  y2: { band: .70, motion: 1.05, cap: 9 },
  y3: { band: 1.05, motion: 1.40, cap: 12 },
  y4: { band: .70, motion: 1.05, cap: 9, radius: 4 },
  y5: { band: .70, motion: 1.05, cap: 9, frames: 8 },
  y6: { band: .70, motion: 1.05, cap: 9, relative: true },
};

// A single dB shift matches the frame power unless a band hits a limit.
// The bounded sum is monotonic in that shift. At ±cap the input power
// lies between the two sums, even when several bands saturate together.
export function match(row, shaped, cap) {
  const target = power(row);
  const adjusted = new Float64Array(40);
  let low = -cap, high = cap;
  let shift = 10 * Math.log10(target / power(shaped));
  for (let pass = 0; pass < 26; pass++) {
    for (let k = 0; k < 40; k++) {
      const lower = Math.max(-110, row[k] - cap);
      const upper = Math.min(0, row[k] + cap);
      adjusted[k] = Math.max(lower, Math.min(upper, shaped[k] + shift));
    }
    const value = power(adjusted);
    if (Math.abs(value - target) <= target * 1e-7) break;
    if (value < target) low = shift;
    else high = shift;
    shift = (low + high) / 2;
  }
  return new Float32Array(adjusted);
}

export function enhance(inputs, rows, { band, motion, cap, radius = 2, frames = 4, relative = false }) {
  if (inputs.length !== rows.length) throw Error("Expected matching spectral frames");
  // Remove broadband level differences before estimating motion. In y6 a
  // quiet stop beside a loud vowel can retain its local spectral changes.
  const level = relative && rows.map((row, i) => inputs[i] ? 10 * Math.log10(power(row)) : 0);
  return rows.map((row, i) => {
    if (!inputs[i]) return row;
    if (row.length !== 40 || !row.every(v => v >= -110 && v <= 0))
      throw Error("Expected 40 active bands from -110 to 0 dB");
    let begin = i, end = i;
    while (begin > i - frames && inputs[begin - 1]) begin--;
    while (end < i + frames && inputs[end + 1]) end++;
    const temporal = new Float64Array(40);
    let total = 0;
    for (let j = begin; j <= end; j++) {
      const weight = frames + 1 - Math.abs(j - i);
      const offset = relative ? level[i] - level[j] : 0;
      total += weight;
      for (let k = 0; k < 40; k++) temporal[k] += weight * (rows[j][k] + offset);
    }
    const shaped = new Float64Array(40);
    for (let k = 0; k < 40; k++) {
      let neighbors = 0;
      for (let d = 1; d <= radius; d++) {
        const weight = radius + 1 - d;
        neighbors += weight * (row[Math.max(0, k - d)] + row[Math.min(39, k + d)]);
      }
      const peak = row[k] - neighbors / (radius * (radius + 1));
      const change = row[k] - temporal[k] / total;
      shaped[k] = row[k] + Math.max(-cap, Math.min(cap, band * peak + motion * change));
    }
    return match(row, shaped, cap);
  });
}
