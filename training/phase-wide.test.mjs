import assert from "node:assert/strict";
import test from "node:test";
import { packed } from "../cpu/weights.mjs";
import { predictWide } from "./phase-wide.mjs";

const lags = [2, 6, 12], widths = [656, 128, 96, 40];
function model(vector) {
  const layers = widths.slice(1).map((n, i) => ({ w: vector(n * widths[i]), b: vector(n) }));
  return { layers, lags };
}

// Evaluate one row at a time in the training file's original layout.
function scalar({ layers }, features, spectra, gain) {
  const base = spectra.map((row, i) => features[i] && row.map(v => (v + 60) / 20));
  return spectra.map((row, i) => {
    if (!features[i]) return row;
    const context = [...features[i], ...base[i]];
    for (const distance of [-2, 2, -6, 6, -12, 12]) {
      const step = Math.sign(distance);
      let j = i;
      while (j !== i + distance && base[j + step]) j += step;
      for (let k = 0; k < 40; k++) context.push(base[j][k] - base[i][k]);
    }
    let input = Float32Array.from(context);
    for (const [layer, { w, b }] of layers.entries()) {
      input = Float32Array.from(b, (bias, r) => {
        let v = Math.fround(bias);
        for (let j = 0; j < input.length; j++)
          v += Math.fround(w[r * input.length + j]) * input[j];
        return layer === 2 ? v : v / (1 + Math.exp(-v));
      });
    }
    return row.map((v, j) => Math.max(-110, Math.min(0, v + 20 * gain * input[j])));
  });
}

test("all bands match scalar inference for training arrays and both English networks", () => {
  let seed = 726359;
  const random = n => Array.from({ length: n }, () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 31 - 1;
  });
  const bytes = Buffer.from(packed, "base64");
  let offset = 0;
  const read = n => Float32Array.from({ length: n }, () => bytes.readFloatLE(4 * offset++));
  for (const net of [model(n => random(n).map(x => x * .04)), model(read), model(read)]) {
    const predict = predictWide(net);
    assert.deepEqual(predict([], [], 1), []);
    for (const [count, gain] of [[31, 1], [1, .6], [13, 1.4]]) {
      const features = Array.from({ length: count }, (_, i) => i === 15 ? null : random(376));
      const rows = features.map(() => {
        const row = random(40).map(x => x * 60 - 55);
        return count === 31 ? Float32Array.from(row) : row;
      });
      const expected = scalar(net, features, rows, gain);
      const actual = predict(features, rows, gain);
      assert.deepEqual(actual, expected);
      if (count === 31) assert.equal(actual[15], rows[15]);
    }
  }
});

test("reject invalid shapes and nonfinite parameters before inference", () => {
  const net = model(n => new Float32Array(n));
  const predict = predictWide(net);
  assert.throws(() => predict([], [], NaN), /Mismatched context frames/);
  assert.throws(() => predict([], [[]], 1), /Mismatched context frames/);
  assert.throws(() => predictWide({ ...net, lags: [2, 6, 11] }), /Invalid context model/);
  assert.throws(() => predictWide({ ...net, layers: [] }), /Invalid context model/);
  for (const layer of net.layers) {
    for (const key of ["w", "b"]) {
      const values = layer[key];
      layer[key] = values.subarray(1);
      assert.throws(() => predictWide(net), /Invalid context weights/);
      layer[key] = values;
      values[values.length - 1] = key === "w" ? Infinity : NaN;
      assert.throws(() => predictWide(net), /Invalid context weights/);
      values[values.length - 1] = 0;
    }
  }
});
