// Estimate how far a consonant sits below its neighboring vowels. Use a
// fixed reference from the unmodified frames so one boost cannot feed another.
import { vowel } from "../plan.mjs";
import { power } from "./phase-blend.mjs";

export const cues = {
  h0: { noise: 1, sonorant: 0 },
  h1: { noise: 0, sonorant: 1 },
  h2: { noise: 1, sonorant: 1 },
  h3: { noise: 1, sonorant: 1, dip: true },
};

const hz = Float64Array.from({ length: 40 }, (_, j) =>
  700 * Math.expm1(j * Math.log1p(10000 / 700) / 39));
const ramp = x => Math.min(1, Math.max(0, x));

export function emphasize(phones, inputs, rows, config) {
  if (inputs.length !== rows.length) throw Error("Expected matching acoustic frames");
  let pi = 0;
  const active = inputs.map((input, i) => {
    const t = i / 100;
    while (pi < phones.length && phones[pi].end <= t) pi++;
    if (input && phones[pi]?.start <= t) return phones[pi];
  });
  const levels = rows.map((r, i) => active[i] ? 10 * Math.log10(power(r)) : 0);
  const dip = new Float32Array(rows.length);
  for (const [i, p] of active.entries()) {
    if (!p || p.syllabic || p.symbol in vowel) continue;
    const noise = p.burst || "fvθðszʃʒ".includes(p.symbol);
    const mode = noise ? config.noise : "ɹlwjmnŋ".includes(p.symbol) ? config.sonorant : 0;
    if (!mode) continue; // Leave stop closures and glottal interruptions alone.
    let reference = -Infinity;
    for (const step of [-1, 1]) {
      for (let n = 1; n <= 13 && active[i + n * step]; n++) {
        const j = i + n * step;
        if (active[j].symbol in vowel)
          reference = Math.max(reference, levels[j] - .45 * n);
      }
    }
    // Only lift quiet phones. Avoid turning a near-silent frame into noise.
    const gap = reference - levels[i];
    const weight = mode * ramp((gap - (noise ? 6 : 2)) / 12) * ramp((40 - gap) / 12);
    if (!weight) continue;
    rows[i] = rows[i].map((v, k) => {
      const f = hz[k];
      const focus = noise ? ramp((f - 650) / 1000) : ramp((f - 170) / 280) * ramp((4600 - f) / 1600);
      const gain = weight * (noise ? .7 + 3.5 * focus : .5 + 2.4 * focus);
      return Math.min(0, v + gain);
    });
    if (config.dip) {
      for (const step of [-1, 1]) {
        for (let n = 1; n <= 3 && active[i + n * step]; n++) {
          const j = i + n * step;
          if (active[j].symbol in vowel && levels[j] > levels[i])
            dip[j] = Math.max(dip[j], .45 * (4 - n) * weight);
        }
      }
    }
  }
  for (const [i, db] of dip.entries())
    if (db) rows[i] = rows[i].map(v => Math.max(-110, v - db));
}
