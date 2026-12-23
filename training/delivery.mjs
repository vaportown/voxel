import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { prepare } from "./phones.mjs";
import { challenge } from "./challenge.mjs";
import { deliveryFeatures, phrase } from "../prosody.mjs";
import { speech } from "../speech.mjs";
import timing from "../timing.mjs";
import rhythm from "../rhythm.mjs";
import { renderVoice } from "../voice.mjs";
import { rate } from "../singer.mjs";

const [work, phase] = process.argv.slice(2);
const read = (path) => JSON.parse(readFileSync(path, "utf8"));
const source = (name) => read(new URL(name + ".json", import.meta.url));
const rows = challenge();

if (phase === "prepare") {
  const corpus = [
    ...source("conversation").filter((row) => row.split === "train"),
    ...source("extended").map((row) => ({ ...row, split: "train" })),
  ];
  const manifest = corpus.map((item) => {
    const { tokens, mark, segments, input, split } = prepare(item);
    return { input, segments, split, features: deliveryFeatures(tokens, mark) };
  });
  if (manifest.length !== 240) throw Error("Expected 240 training sentences");
  writeFileSync(join(work, "manifest.json"), JSON.stringify(manifest));
} else if (phase === "validation" || phase === "test") {
  const variants = read(join(work, "variants.json"));
  const weights = read(join(work, "fit.json"));
  for (const [i, row] of rows.entries()) {
    if (row.split !== phase) continue;
    const { tokens, mark } = prepare(row);
    for (const [name, mix] of Object.entries(variants)) {
      if (!/^[a-z]+$/.test(name)) throw Error("Invalid take");
      const profile = { ...weights, ...mix };
      const line =
        name === "baseline"
          ? speech(row.text).line
          : phrase(
              tokens,
              mark,
              { pitch: 175, speed: 1, expression: 1, rhythm: 1, delivery: 1 },
              timing,
              rhythm,
              profile,
            );
      const pcm = renderVoice(line);
      if (
        rate !== 24000 ||
        !pcm.some(Boolean) ||
        !pcm.every((x) => Number.isFinite(x) && Math.abs(x) <= 1)
      )
        throw Error("Invalid synthesis for " + row.text);
      writeFileSync(join(work, "take-" + i + "-" + name + ".f32"), pcm);
    }
  }
} else throw Error("Expected prepare, validation, or test");
