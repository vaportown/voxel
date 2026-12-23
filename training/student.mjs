import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import profile from "../contour-profile.mjs";
import { contextDimensions as inputs, frames } from "../contour.mjs";
import { Singer, rate } from "../singer.mjs";
import { speech } from "../speech.mjs";

export function trainingRows() {
  const read = (name) =>
    JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
  const rows = [
    ...read("conversation").filter((row) => row.split === "train"),
    ...read("extended"),
  ];
  if (rows.length !== 240 || new Set(rows.map((row) => row.text)).size !== 240)
    throw Error("Expected 240 distinct training sentences");
  return rows;
}

export function writeStudent(work, corpus = trainingRows()) {
  const { version, layers } = profile;
  if (rate !== 24000 || version !== 2 || layers.at(-1).b.length !== 40)
    throw Error("Expected the 24 kHz speech model with 40 output bands");
  mkdirSync(work, { recursive: true });
  const rows = corpus.map(({ text, split = "train" }, i) => {
    if (split !== "train") throw Error("Expected a training sentence");
    const { line, guesses } = speech(text, { delivery: "classic" });
    if (guesses.length) throw Error("Missing pronunciation for " + text);
    const source = new Singer(line);
    const { frames: samples, score } = source;
    const count = Math.ceil(samples / 240);
    const dry = new Float32Array(samples);
    const features = new Float32Array(count * inputs);
    // Keep silent hops in place so feature and audio offsets stay aligned.
    let offset = 0;
    for (const x of frames(line, count, score.lead, score, version)) {
      if (x !== null) features.set(x, offset);
      offset += inputs;
    }
    if (
      source.read(dry) !== samples ||
      !dry.some(Boolean) ||
      !dry.every(Number.isFinite) ||
      !features.every(Number.isFinite)
    )
      throw Error("Invalid student data for " + text);
    writeFileSync(join(work, `fit-${i}-dry.f32`), dry);
    writeFileSync(join(work, `fit-${i}-features.f32`), features);
    return { text, samples, frames: count };
  });
  writeFileSync(
    join(work, "student.json"),
    JSON.stringify({ version, layers, inputs, rows }),
  );
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv.length !== 3) throw Error("Run node training/student.mjs WORK");
  writeStudent(process.argv[2]);
}
