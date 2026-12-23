import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { predictor } from "../contour.mjs";
import { renderer as lab, main } from "./lab-render.mjs";
import { shapeSource } from "./lab-source.mjs";
import { blends, blend } from "./phase-blend.mjs";
import { synths, synth } from "./phase-synth.mjs";
import { predictWide, wide } from "./phase-wide.mjs";

import { pulses, pulse } from "./phase-pulse.mjs";
import { filters, filtered } from "./phase-filter.mjs";

export const families = { wide, blends, synths, pulses, filters };

export function renderer(work) {
  const load = name => JSON.parse(readFileSync(join(work, name + ".json")));
  const prior = predictor(load("prior/w12"));
  const model = load("out/source"), d2 = load("out/sources").d2;
  let context;
  const render = lab(work, (name, source, inputs, rows) => {
    if (Object.hasOwn(wide, name)) {
      context ??= predictWide(load("out/context-net"));
      const { gain, correction } = wide[name];
      const prediction = context(inputs, inputs.map(prior), gain);
      if (correction)
        shapeSource(source, prediction, inputs, model, { ...d2, amount: correction });
      return prediction;
    }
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
    const tilt = line.map(([p, d, ipa, g]) => [p + ratio, d, ipa,
      { ...g, pitch: g.pitch.map(v => v + ratio) }]);
    return render("d2", tilt, { ...voice, breath: Number(name[1]) & 2 ? 0.10 : 0.24 });
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") console.log(JSON.stringify(families));
  else main(...process.argv.slice(2), renderer);
}
