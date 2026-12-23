// Check the very same 24 kHz takes sent to the recognition workers.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { rate } from "../tract.mjs";
import { feedback, onsets } from "./feedback.mjs";
import { boundaries } from "./stop-wave.mjs";

const read = file => readFileSync(join(process.argv[2], file));
const dictionary = parseDictionary(read("cmudict.dict").toString("utf8"));
const rows = JSON.parse(read("fresh.json"));
for (const [i, row] of rows.entries()) {
  const { line } = speech(row.text, { dictionary });
  const events = onsets(plan(line));
  assert.equal(events.length, Number(row.set !== "control"));
  const reference = read(`fresh-${i}-sm2.f32`);
  for (const name of row.names.filter(n => Object.hasOwn(feedback, n))) {
    const take = read(`fresh-${i}-${name}.f32`);
    assert.equal(take.length, reference.length);
    assert.equal(take.equals(reference), row.set === "control", row.text);
    if (events.length) {
      const parts = boundaries(events[0]);
      const byte = t => Float32Array.BYTES_PER_ELEMENT * Math.ceil(t * rate);
      const start = byte(parts[0][0]), end = byte(parts.at(-1)[1]);
      assert.ok(take.subarray(0, start).equals(reference.subarray(0, start)), row.text);
      assert.ok(take.subarray(end).equals(reference.subarray(end)), row.text);
    }
  }
}
console.log("Verified /p/ boundaries and control waveforms for", rows.length, "sentences");
