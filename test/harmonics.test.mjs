import assert from "node:assert/strict";
import test from "node:test";
import { singHarmonics, width } from "../harmonics.mjs";
const n = 12007;
function frame(hz, index, level) {
  const row = new Float32Array(width * (1 + Math.ceil(n / 240)));
  for (let i = 0; i < row.length; i += width) {
    row[i] = hz;
    row[i + index] = level;
  }
  return row;
}
test("partial strength is RMS, with a tapered boundary and a silent band above Nyquist", () => {
  const y = singHarmonics(frame(250, 2, 0.2), n);
  assert.equal(y.length, n);
  assert.ok(y[0] === 0);
  assert.ok(y.at(-1) === 0);
  const v = y.slice(240, 11760);
  assert.ok(
    Math.abs(Math.sqrt(v.reduce((s, x) => s + x * x, 0) / v.length) - 0.2) <
      1e-5,
  );
  assert.ok(Math.abs(v[12] - v[60]) < 1e-5);
  assert.ok(singHarmonics(frame(800, 16, 0.4), n).every((x) => x === 0));
});
test("noise is repeatable, independent for each take, and bounded", () => {
  const f = frame(360, 38, 0.07),
    y = singHarmonics(f, n, 9);
  assert.ok(y.some(Boolean) && y.every((x) => Math.abs(x) <= 1));
  assert.deepEqual(y, singHarmonics(f, n, 9));
  const other = singHarmonics(f, n, 10);
  assert.ok(y.some((x, i) => x !== other[i]));
  assert.ok(singHarmonics(frame(440, 1, 1), n).every((x) => Math.abs(x) <= 1));
});
test("validate the entire control stream before synthesis", () => {
  const f = frame(440, 1, 0.35);
  for (const length of [0, NaN, 1.5, 30 * 24000 + 1])
    assert.throws(() => singHarmonics(f, length));
  assert.throws(() => singHarmonics(f.slice(0, -1), n));
  assert.throws(() => singHarmonics(f, n, 0.5));
  assert.throws(() => singHarmonics(frame(39, 1, 0.5), n));
  for (const bad of [NaN, -0.01, 1.01]) {
    f[f.length - 1] = bad;
    assert.throws(() => singHarmonics(f, n));
  }
});

test("rapid glides suppress an overtone as it crosses Nyquist inside a frame", () => {
  const f = frame(350, 22, 0.15);
  for (let i = width; i < f.length; i += width) f[i] = 950;
  const y = singHarmonics(f, n);
  assert.ok(y.slice(1, 60).some(Boolean));
  assert.ok(y.slice(80).every((x) => x === 0));
});
