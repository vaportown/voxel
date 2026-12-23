// The regression target averages over possible teacher deliveries. Test
// restoring the spectral peaks and the changing energy of adjacent phones.
import { power } from "./phase-blend.mjs";

export const details = {
  m0: { band: .35, motion: 0, follow: false },
  m1: { band: .70, motion: 0, follow: true },
  m2: { band: 0, motion: .35, follow: false },
  m3: { band: .35, motion: .35, follow: true },
  m4: { band: .35, motion: .70, follow: true },
  m5: { band: .70, motion: .35, follow: false },
};

export function contrast(inputs, rows, {band, motion}) {
  if (inputs.length !== rows.length) throw Error("Expected matching spectral frames");
  return rows.map((row, i) => {
    if (!inputs[i]) return row;
    let first = i, last = i;
    while (first > i - 4 && inputs[first - 1]) first--;
    while (last < i + 4 && inputs[last + 1]) last++;
    const shaped = row.map((level, k) => {
      let smooth = 0, total = 0;
      for (let j = first; j <= last; j++) {
        const weight = 5 - Math.abs(i-j);
        smooth += weight * rows[j][k];
        total += weight;
      }
      const average = (row[Math.max(0,k-2)] + 2 * row[Math.max(0,k-1)] +
        2 * row[Math.min(39,k+1)] + row[Math.min(39,k+2)]) / 6;
      const correction = band * (level - average) + motion * (level - smooth / total);
      return level + Math.max(-6, Math.min(6, correction));
    });
    // Match the integrated frame power. Preserve the learned stress contour.
    const shift = 10 * Math.log10(power(row) / power(shaped));
    return shaped.map(v => Math.min(0, Math.max(-110, v + shift)));
  });
}
