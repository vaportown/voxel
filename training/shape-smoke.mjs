import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { speech } from "../speech.mjs";
import { families, renderer } from "./shape-render.mjs";

const render = renderer(process.argv[2]);
const { line, guesses } = speech("Please put the box on the table.");
assert.deepEqual(guesses, []);
const saved = structuredClone(line);
const reference = render("m4", line);
assert.deepEqual(render("sham", line), reference);
const fingerprints = new Set();
const lanes = process.argv[3] ? [process.argv[3]] : ["accents", "clarity", "strength", "sequence", "split"];
for (const id of ["m4", ...lanes.flatMap(k => Object.keys(families[k]))]) {
  const wave = render(id, line);
  assert.equal(wave.length, reference.length);
  assert.ok(wave.some(Boolean) && wave.every(v => Math.abs(v) <= 1));
  const hash = createHash("sha256").update(wave).digest("hex");
  assert.ok(!fingerprints.has(hash), id);
  fingerprints.add(hash);
  assert.deepEqual(line, saved);
}
console.log(fingerprints.size, "distinct takes,", reference.length, "samples, sham matches m4");
