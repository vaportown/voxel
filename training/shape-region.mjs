import { vowel } from "../plan.mjs";
import { power } from "./phase-blend.mjs";

// Fade between the corrected target and an energy-matched sharpening.
// One setting uses detail in sustained vowels, the other at transitions
// and consonants. The central 20 ms ramp never reaches across a rest.
export function localize(phones, inputs, base, sharp, region) {
  if (!["edge", "vowel"].includes(region) || base.length !== inputs.length || sharp.length !== inputs.length)
    throw Error("Expected a contrast region and matching frame arrays");
  let pi = 0;
  for (let i = 0; i < base.length; i++) {
    if (!inputs[i]) continue;
    const time = i / 100;
    while (pi < phones.length && time >= phones[pi].end) pi++;
    const p = phones[pi];
    const margin = p && p.symbol in vowel ? Math.min(time - p.start, p.end - time) : 0;
    const u = Math.min(1, Math.max(0, (margin - .005) / .020));
    const weight = u * u * (3 - 2 * u);
    const mix = region === "vowel" ? weight : 1 - weight;
    if (mix === 1) continue;
    const row = base[i];
    if (mix === 0) {
      sharp[i] = row.slice();
      continue;
    }
    const levels = sharp[i].map((v, k) => row[k] + mix * (v - row[k]));
    const gain = 10 * Math.log10(power(row) / power(levels));
    sharp[i] = levels.map(x => Math.min(0, Math.max(-110, x + gain)));
  }
}
