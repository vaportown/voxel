import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { predictor } from "../contour.mjs";
import { renderer as lab, main } from "./lab-render.mjs";
import { shapeSource } from "./lab-source.mjs";
import { blends, blend } from "./phase-blend.mjs";
import { synths, synth } from "./phase-synth.mjs";
import { predictWide, wide } from "./phase-wide.mjs";

export const families = { wide, blends, synths };

export function renderer(work) {
  const load = name => JSON.parse(readFileSync(join(work, name + ".json")));
  const prior = predictor(load("prior/w12"));
  const model = load("out/source"), d2 = load("out/sources").d2;
  let context;
  return lab(work, (name, source, inputs, rows) => {
    if (Object.hasOwn(wide, name)) {
      context ??= predictWide(load("out/wide"));
      const { gain, correction } = wide[name];
      const prediction = context(inputs, inputs.map(prior), gain);
      if (correction)
        shapeSource(source, prediction, inputs, model, { ...d2, amount: correction });
      return prediction;
    }
    shapeSource(source, rows, inputs, model, d2);
    if (Object.hasOwn(blends, name)) return blend(source, inputs, rows, inputs.map(prior), blends[name]);
    if (Object.hasOwn(synths, name)) return synth(source, rows, synths[name]);
    throw Error("Unknown voice");
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") console.log(JSON.stringify(families));
  else main(...process.argv.slice(2), renderer);
}
