// Listen to one identical score with and without the newly built filter.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { songs } from "../examples.mjs";
import { parseScore } from "../score.mjs";
import { render, rate } from "../singer.mjs";
import { wav } from "../wav.mjs";

const dir = process.argv[2];
const model = JSON.parse(readFileSync(join(dir, "envelope.json")));
const line = parseScore(songs["Held-out lyrics"]);
const dry = render(line, { articulation: 0 }),
  wet = render(line, { envelope: model, articulation: 0 });
const power = (x) => x.reduce((sum, v) => sum + v * v, 0);
const gain = Math.sqrt(power(dry) / power(wet));
const both = new Float32Array(2 * dry.length + rate);
both.set(dry);
both.set(
  wet.map((x) => x * gain),
  dry.length + rate,
);
const peak = both.reduce((a, b) => Math.max(a, Math.abs(b)), 0);
if (!Number.isFinite(peak) || !peak) throw Error("Invalid audio");
writeFileSync(
  join(dir, "compare.wav"),
  wav(both.map((x) => (x * 0.88) / peak)),
);
