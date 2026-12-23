// Run the selected model from a downloaded report with no training software.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { createHash } from "node:crypto";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { wav } from "../wav.mjs";

const [, , root, target, ...words] = process.argv;
if (!root || !target || !target.endsWith(".wav"))
  throw Error("Supply the model directory, a new .wav path, and optional text");
const work = resolve(root);
const read = name => JSON.parse(readFileSync(join(work, "out", name + ".json")));
const { winner, sha256, run } = read("locked");
const cycle = run === "51372258562";
const flow = run === "51369431538";
const transfer = run === "51363571346";
const clarity = run === "51356810069";
const follow = run === "51346530870";
const shape = Object.hasOwn(sha256, "dynamic");
const report = read(cycle ? "cycletext" : flow ? "passage" : transfer ? "words" : clarity ? "newtext" : follow ? "holdback" : shape ? "held" : "confirm");
const { renderer } = shape ? await import("./shape-render.mjs") : await import("./phase-render.mjs");
if (shape) {
  const expected = JSON.parse(readFileSync(new URL(cycle ? "cycle-choice.json" : flow ? "flow-choice.json" : transfer ? "word-choice.json" : clarity ? "phone-choice.json" : follow ? "shape-range.json" : "shape-selection.json", import.meta.url)));
  if (cycle && createHash("sha256").update(readFileSync(new URL("cycle-net.json", import.meta.url))).digest("hex") !== expected.periodicity)
    throw Error("Mismatched periodicity model");
  if (cycle && createHash("sha256").update(readFileSync(new URL("cycle-fit.json", import.meta.url))).digest("hex") !== expected.trainingMean)
    throw Error("Mismatched periodicity baseline");
  if (transfer && createHash("sha256").update(readFileSync(new URL("word-vowels.json", import.meta.url))).digest("hex") !== expected.vowelMap)
    throw Error("Mismatched vowel shapes");
  if (clarity && createHash("sha256").update(readFileSync(new URL("phone-map.json", import.meta.url))).digest("hex") !== expected.phoneMap)
    throw Error("Mismatched phone classifier");
  if (expected.winner !== winner || expected.run !== report.selectionRun)
    throw Error("Mismatched speech experiment");
  for (const [name, digest] of Object.entries(expected.sha256)) check("out/" + name + ".json", digest);
  check("cmudict.dict", "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22");
}
if (report.winner !== winner) throw Error("Inconsistent speech result");
for (const [name, digest] of Object.entries(report.parents)) {
  if (!["cache/adapted.json", "out/source.json", "out/sources.json", "prior/w12.json"].includes(name))
    throw Error("Unexpected input file");
  check(name, digest);
}
for (const name of ["context-net", "recurrent", "dilated"]) check("out/" + name + ".json", sha256[name]);

function check(file, expected) {
  if (createHash("sha256").update(readFileSync(join(work, file))).digest("hex") !== expected)
    throw Error("Mismatched weights in " + file);
}

const dictionary = parseDictionary(readFileSync(join(work, "cmudict.dict"), "utf8"));
const first = report.rows[0];
const text = words.length ? words.join(" ") : first.text;
const { line, guesses } = speech(text, { dictionary });
if (guesses.length) console.warn("Estimated pronunciations", guesses);
const pcm = renderer(work)(winner, line);
const rms = Math.sqrt(pcm.reduce((s, v) => s + v * v, 0) / pcm.length);
if (!words.length && Math.abs(rms - first.audio[winner].rms) > 1e-6)
  throw Error("The replay differs from the recorded audio level");
writeFileSync(target, wav(pcm), { flag: "wx" });
console.log(winner, text, pcm.length, "samples at 24 kHz", rms, "RMS");
