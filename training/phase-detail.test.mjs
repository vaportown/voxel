import assert from "node:assert/strict";
import test from "node:test";
import { power } from "./phase-blend.mjs";
import { contrast, details } from "./phase-detail.mjs";

test("restore local contrast without raising frame energy or looking across rests", () => {
  const flat = new Float32Array(40).fill(-60);
  const peak = flat.slice();
  peak[15] = -46;
  const rest = new Float32Array(40).fill(-120);
  const inputs = [1, 1, 1, null, 1];
  const rows = [flat, peak, flat, rest, flat];
  for (const config of Object.values(details)) {
    const adjusted = contrast(inputs, rows, config);
    assert.deepEqual(adjusted[3], rest);
    assert.deepEqual(adjusted[4], flat);
    assert.ok(adjusted[1][15] - adjusted[1][13] > 14);
    assert.equal(peak[15], -46);
    for (let i = 0; i < rows.length; i++)
      assert.ok(Math.abs(power(rows[i])/power(adjusted[i]) - 1) < 1e-5);
  }
});
