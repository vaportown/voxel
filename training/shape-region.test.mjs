import test from "node:test";
import assert from "node:assert/strict";
import { localize } from "./shape-region.mjs";
import { power } from "./phase-blend.mjs";

test("vowel and edge settings select complementary parts of the score", () => {
  const row = new Float32Array(40).fill(-40), peak = row.slice();
  peak[8] = -35;
  const frames = Array(13).fill(row);
  const phones = [{ symbol: "s", start: 0, end: .02 }, { symbol: "ɑ", start: .04, end: .12 }];
  const inputs = frames.map((_, i) => i !== 2);
  const edges = Array(13).fill(peak), vowels = edges.slice();
  localize(phones, inputs, frames, edges, "edge");
  localize(phones, inputs, frames, vowels, "vowel");
  for (const i of [0, 1, 3, 4, 12]) {
    assert.deepEqual(edges[i], peak);
    assert.deepEqual(vowels[i], row);
  }
  assert.deepEqual(edges[8], row);
  assert.deepEqual(vowels[8], peak);
  assert.equal(edges[2], peak);
  assert.equal(vowels[2], peak);
  for (const v of [edges[5], vowels[5]]) {
    assert.ok(v[8] > row[8] && v[8] < peak[8]);
    assert.ok(Math.abs(power(v) / power(row) - 1) < 1e-5);
  }
});
