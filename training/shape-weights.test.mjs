import test from "node:test";
import assert from "node:assert/strict";
import { interpolate, weights } from "./shape-weights.mjs";

const model = n => ({ lags: [2,6,12], layers: [8,40].map(k => ({
  w: Array(k * 3).fill(n), b: Array(k).fill(n),
})) });
test("weight interpolation preserves both endpoints and rejects incompatible features", () => {
  const a = model(1), b = model(3);
  assert.deepEqual(interpolate(a,b, weights.wt0), a);
  assert.deepEqual(interpolate(a,b, { fraction: 1 }), b);
  assert.deepEqual(interpolate(a,b, { fraction: .5 }), model(2));
  assert.throws(() => interpolate(a,b, { fraction: NaN }));
  assert.throws(() => interpolate(a,{...b,lags:[]}, weights.wt0));
  b.layers[1].w.pop();
  assert.throws(() => interpolate(a,b, weights.wt1));
});
test("only the high frequency output filters keep the original weights", () => {
  const a = model(1), b = model(3);
  const result = interpolate(a,b, weights.wt3);
  assert.deepEqual(result.layers[0], b.layers[0]);
  for (const [key, width] of [["w",3],["b",1]]) {
    assert.deepEqual(result.layers[1][key], [...Array(width * 28).fill(3), ...Array(width * 12).fill(1)]);
  }
  assert.deepEqual(a, model(1));
  assert.deepEqual(b, model(3));
});
