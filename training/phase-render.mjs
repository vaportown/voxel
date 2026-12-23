import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { predictor } from "../contour.mjs";
import { renderer as lab, main } from "./lab-render.mjs";
import { shapeSource } from "./lab-source.mjs";
import { blends, blend } from "./phase-blend.mjs";
import { synths, synth } from "./phase-synth.mjs";
import { predictWide, wide } from "./phase-wide.mjs";
import { predictRecurrent } from "./phase-gru.mjs";
import { predictDilated } from "./phase-conv.mjs";
import { pulses, pulse } from "./phase-pulse.mjs";
import { impulses, impulse } from "./phase-impulse.mjs";
import { contrast, details } from "./phase-detail.mjs";
import { filters, filtered } from "./phase-filter.mjs";

function sequence(prefix) {
  const cases = Object.fromEntries([0, 1].flatMap(correction => [0.65, 1, 1.3].map((gain, i) =>
    [prefix + (3 * correction + i), { gain, correction }])));
  cases[prefix + 6] = { gain: 1, correction: 1, follow: true };
  cases[prefix + 7] = { gain: 1, correction: 1.5, follow: true };
  return cases;
}
const gru = sequence("g"), conv = sequence("c");
const aligned = {
  a0: { gain: 1, correction: 1, follow: true },
  a1: { gain: 0.65, correction: 1, follow: true },
  a2: { gain: 1, correction: 1.5, follow: true },
  a3: { gain: 1, correction: 1.5 },
  a4: { gain: 1, correction: 2, follow: true },
  a5: { gain: 1.35, correction: 1, follow: true },
};
export const families = { wide, blends, synths, pulses, filters, gru, conv, aligned, impulses, details };

export function renderer(work) {
  const load = name => JSON.parse(readFileSync(join(work, name + ".json")));
  const prior = predictor(load("prior/w12"));
  const model = load("out/source"), d2 = load("out/sources").d2;
  const refinements = Object.fromEntries([...Object.keys(impulses), ...Object.keys(details)]
    .map(k => [k, wide.n5]));
  const models = [
    [{ ...wide, ...aligned, ...refinements }, "context-net", predictWide],
    [gru, "recurrent", predictRecurrent],
    [conv, "dilated", predictDilated],
  ];
  const predictors = new Map();
  const render = lab(work, (name, source, inputs, baseline) => {
    for (const [settings, file, factory] of models) {
      if (!Object.hasOwn(settings, name)) continue;
      if (!predictors.has(file)) predictors.set(file, factory(load("out/" + file)));
      const { gain, correction } = settings[name];
      const prediction = predictors.get(file)(inputs, inputs.map(prior), gain);
      if (correction)
        shapeSource(source, prediction, inputs, model, { ...d2, amount: correction });
      if (Object.hasOwn(impulses, name)) return impulse(source, inputs, prediction, impulses[name]);
      if (Object.hasOwn(details, name)) {
        const adjusted = contrast(inputs, prediction, details[name]);
        return details[name].follow ? filtered(source, inputs, adjusted, filters.f2) : adjusted;
      }
      if (settings[name].follow) return filtered(source, inputs, prediction, filters.f2);
      return prediction;
    }
    const rows = baseline();
    if (Object.hasOwn(filters, name)) {
      const cfg = filters[name];
      if (cfg.amount !== 0) shapeSource(source, rows, inputs, model, d2);
      return filtered(source, inputs, rows, cfg);
    }
    shapeSource(source, rows, inputs, model, d2);
    if (Object.hasOwn(pulses, name)) return pulse(source, inputs, rows, pulses[name]);
    if (Object.hasOwn(blends, name)) return blend(source, inputs, rows, inputs.map(prior), blends[name]);
    if (Object.hasOwn(synths, name)) return synth(source, rows, synths[name]);
    throw Error("Unknown voice");
  });
  return (name, line, voice) => {
    if (!/^v[0-3]$/.test(name)) return render(name, line, voice);
    const ratio = Number(name[1]) & 1 ? 12 * Math.log2(150 / 175) : 0;
    const tilt = line.map(([p, d, ipa, g]) => p === null ? [p, d, ipa] : [p + ratio, d, ipa,
      { ...g, pitch: g.pitch.map(v => v + ratio) }]);
    return render("d2", tilt, { ...voice, breath: Number(name[1]) & 2 ? 0.10 : 0.24 });
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") console.log(JSON.stringify(families));
  else main(...process.argv.slice(2), renderer);
}
