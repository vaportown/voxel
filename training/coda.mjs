// Render Source once per utterance. Fit the two crossfades on its physical
// signal and reuse identical renders across settings.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { speech } from "../speech.mjs";
import { parseDictionary } from "../english.mjs";
import { codaMix } from "../quality.mjs";
import { render } from "../singer.mjs";
import { sourceVoice } from "../voice.mjs";
import { challenge, confirm, generalization } from "./challenge.mjs";

const [dir, split] = process.argv.slice(2);
if (!["fit", "probe", "benchmark"].includes(split))
  throw Error("Unknown split");
const read = (name) => readFileSync(join(dir, name), "utf8");
const options =
  split === "benchmark"
    ? {}
    : { dictionary: parseDictionary(read("cmudict.dict")) };
const rows =
  split === "benchmark"
    ? [...challenge().slice(12), ...confirm(), ...generalization()]
    : JSON.parse(
        readFileSync(new URL("coda-lines.json", import.meta.url)),
      ).filter((r) => r.split === split);
const weights = JSON.parse(read("weights.json"));
const manifest = [];
for (const [index, { text, target }] of rows.entries()) {
  const { line, guesses } = speech(text, options);
  if (guesses.length) throw Error("Missing pronunciation in " + text);
  const stream = sourceVoice(line, {}, "projection");
  const phones = stream.source.score.phones;
  const wet = new Float32Array(stream.frames);
  stream.read(wet);
  const dry = render(line);
  const codas = phones.filter(
    (p) => p.burst && p.symbol === "p" && p.start > p.group.start,
  );
  if (
    target &&
    (codas.length !== 1 || !codaMix(phones, { final: [1, 1], linked: [1, 1] }))
  )
    throw Error("Expected one vowel followed by coda /p/ in " + text);
  const context = target ? (codas[0].linked ? "linked" : "final") : null;
  if (
    target &&
    (context === "final") !==
      text
        .slice(0, -1)
        .toLowerCase()
        .endsWith(" " + target)
  )
    throw Error("Unexpected target position in " + text);
  const files = [];
  for (const [k, setting] of weights.entries()) {
    const mix = codaMix(phones, setting);
    const pcm = mix
      ? wet.map((x, i) => {
          const a = mix(i);
          return a * x + (1 - a) * dry[i];
        })
      : wet;
    if (
      dry.length !== wet.length ||
      !pcm.some(Boolean) ||
      !pcm.every((x) => Math.abs(x) <= 1)
    )
      throw Error("Invalid voice output");
    const same = k && pcm.every((x, i) => x === wet[i]);
    const name = split + "-" + index + "-" + (same ? 0 : k) + ".f32";
    if (!same) writeFileSync(join(dir, name), pcm);
    files.push(name);
  }
  manifest.push({ text, target, context, files });
}
writeFileSync(join(dir, split + ".json"), JSON.stringify(manifest));
