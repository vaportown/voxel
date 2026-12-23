import test from "node:test";
import assert from "node:assert/strict";
import { distribute } from "./phase-filter.mjs";

test("the projected fundamental follows requested pitch while preserving power", () => {
  const x = new Float32Array(40).fill(-38);
  const power = y => y.reduce((sum, db, i) => sum + (i ? 1 : 0.5) * 10 ** (db / 10)
      * Math.exp(i * Math.log1p(10000 / 700) / 39), 0);
  for (const f of [110, 175, 200, 240, 440]) {
    const y = distribute(x, f, 1);
    assert.ok(Math.abs(power(y) / power(x) - 1) < .00001);
    assert.ok(y[0] < x[0]);
    assert.ok(y[Math.round(Math.log1p(f / 700) * 39 / Math.log1p(10000 / 700))] > x[0]);
    assert.deepEqual(y.slice(-20), x.slice(-20));
  }
  assert.deepEqual(x, new Float32Array(40).fill(-38));
  assert.equal(distribute(x, 175, 0), x);
  assert.throws(() => distribute(x, NaN, 1));
});
