import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { power } from "./phase-blend.mjs";
import { profile, restoreVowels, vowels } from "./word-vowels.mjs";

const fit = JSON.parse(readFileSync(new URL("word-vowels.json", import.meta.url)));
function frame(code, edge = 1) {
  const x = new Float32Array(205);
  x[80 + code] = 2;
  x[202] = x[203] = edge;
  return x;
}

test("profile removes level and tilt before smoothing, including partial edge windows", () => {
  const flat = Float64Array.from({ length: 40 }, (_, k) => -70 + k);
  assert.ok(profile(flat).every(v => Math.abs(v) < 1e-10));
  flat[0] += 3;
  flat[39] += 3;
  const p = profile(flat);
  for (const [k, expected] of [[0, .85], [1, .60], [2, .45], [3, -.15], [39, .85]])
    assert.ok(Math.abs(p[k] - expected) < 1e-9);
});

test("vowels retain power and frame count, preserving silence, consonants, edges and unsupported phones", () => {
  const inputs = [null, frame(8), frame(22), frame(3, 0), frame(3)];
  const row = new Float32Array(40).fill(-40);
  const rows = inputs.map(() => row);
  for (const config of Object.values(vowels)) {
    const result = restoreVowels(inputs, rows, fit, config);
    assert.equal(result.length, rows.length);
    for (const r of result.slice(0, 4)) assert.equal(r, row);
    const v = result[4];
    assert.notDeepEqual(v, row);
    assert.ok(v.every(db => Math.abs(db + 40) <= 4));
    assert.ok(Math.abs(power(v) / power(row) - 1) < 1e-6);
  }
  assert.ok(row.every(v => v === -40));
  assert.throws(() => restoreVowels([frame(3)], [], fit, vowels.vv0));
  assert.throws(() => restoreVowels([frame(3)], [[NaN]], fit, vowels.vv0));
});

test("adaptive restoration leaves a strong vowel alone", () => {
  const row = Float64Array.from(fit.shape.i, v => -50 + v * 4);
  assert.equal(restoreVowels([frame(3)], [row], fit, vowels.vv0)[0], row);
});
