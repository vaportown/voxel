// Predict the periodic share of voiced speech before the two independent
// spectral projections. The four frequency ranges match cycle_fit.py.
import { readFileSync } from "node:fs";
import { periodicFeatures } from "./cycle-features.mjs";

const band = Uint8Array.from({ length: 40 }, (_, j) => {
  const hz = 700 * Math.expm1(j * Math.log1p(10000 / 700) / 39);
  return hz < 1000 ? 0 : hz < 3000 ? 1 : hz < 6000 ? 2 : 3;
});
let trained;

// cy10 uses the training mean to separate the effect of phonetic
// conditioning from the effect of adding noise at a fixed ratio.
export const cycle = {
  cy0: { blend: .07 },
  cy1: { blend: .2 },
  cy2: { blend: .55 },
  cy3: { blend: 1, floor: .15 },
  cy4: { blend: .2, bands: 3 },
  cy5: { blend: .55, bands: 3 },
  cy6: { blend: .2, region: "vowel" },
  cy7: { blend: .2, region: "consonant" },
  cy8: { blend: .55, region: "edge" },
  cy9: { blend: .55, floor: .45 },
  cy10: { blend: .2, constant: true },
  cy11: { blend: .2, region: "edge" },
};
let mean;

export function applyCycle(tone, air, x, vowel, config) {
  const { region } = config;
  if (region === "vowel" && !vowel || region === "consonant" && vowel) return;
  // Weight transitions over the first and last 40 ms of a phone.
  const blend = region === "edge" ? config.blend * (1 - Math.min(x[202], x[203])) : config.blend;
  cyclePower(tone, air, x, { ...config, blend });
}

function layer(input, weights, bias, activation) {
  if (!weights?.length || weights.length !== bias?.length)
    throw Error("Expected one bias per periodicity unit");
  return weights.map((row, i) => {
    if (row.length !== input.length) throw Error("Unexpected periodicity input width");
    let value = bias[i];
    for (let j = 0; j < input.length; j++) value += row[j] * input[j];
    if (!Number.isFinite(value)) throw Error("Invalid periodicity prediction");
    return activation(value);
  });
}

export function predictPeriodicity(x, net) {
  const input = periodicFeatures(x);
  net ??= trained ??= JSON.parse(readFileSync(new URL("cycle-net.json", import.meta.url)));
  if (net.w2?.length !== 4) throw Error("Expected four periodicity bands");
  // The fit folds feature centering and scaling into the first layer.
  const hidden = layer(input, net.w1, net.b1, Math.tanh);
  return layer(hidden, net.w2, net.b2, z => 1 / (1 + Math.exp(-Math.max(-80, Math.min(80, z)))));
}

const valid = row => row?.length === 40 && row.every(db => db >= -120 && db <= 0);

// Only the remaining tone can move to air. This retains the breath control
// and never transfers noise into an unvoiced carrier. Floor is the smallest
// learned fraction to retain before interpolation with the original split.
export function cyclePower(tone, air, x, { blend, floor = 0, net, bands = 4, lowerBand = 0, constant = false }) {
  if (!(Number.isFinite(blend) && blend >= 0 && blend <= 1 &&
        Number.isFinite(floor) && floor >= 0 && floor <= .8))
    throw Error("Invalid periodicity blend or floor");
  if (!blend || !x || x[205] || x[206] === 0) return;
  if (tone === air || !valid(tone) || !valid(air)) throw Error("Expected two 40-band power targets");
  if (constant) mean ??= JSON.parse(readFileSync(new URL("cycle-fit.json", import.meta.url))).trainMean;
  const periodic = constant ? mean : predictPeriodicity(x, net);
  for (let j = 0; j < 40; j++) {
    if (band[j] < lowerBand || band[j] >= bands) continue;
    const fraction = blend * (1 - Math.max(floor, periodic[band[j]]));
    const t = 10 ** (tone[j] / 10), a = 10 ** (air[j] / 10);
    // Respect both output limits, including already silent bands.
    const retained = Math.max(1e-12, t * (1 - fraction), t - (1 - a));
    if (retained >= t) continue;
    tone[j] = 10 * Math.log10(retained);
    air[j] = 10 * Math.log10(a + (t - retained));
  }
}
