import assert from "node:assert/strict";
import test from "node:test";
import { singSpectrum, spectrumWidth as width, partials } from "../harmonics.mjs";

const n = 24000, rows = n / 120 + 1;
function control(pairs, air = 0) {
  const data = new Float32Array(rows * width);
  for (let i = 0; i < rows; i++) {
    data.set(pairs, i * width);
    data[i * width + 2 * partials + 13] = air;
  }
  return data;
}
function level(y, hz) {
  let x = 0, z = 0;
  for (let i = 2400; i < 21600; i++) {
    const angle = 2 * Math.PI * i * hz / 24000;
    x += y[i] * Math.sin(angle);
    z += y[i] * Math.cos(angle);
  }
  return Math.SQRT2 * Math.hypot(x, z) / 19200;
}

test("off-grid partials keep independent pitch and RMS without noise", () => {
  const f = control([320, 0.17, 445, 0.05, 3210, 0.09]);
  const y = singSpectrum(f, n);
  for (const [hz, rms] of [[320, 0.17], [445, 0.05], [3210, 0.09]])
    assert.ok(Math.abs(level(y, hz) - rms) < 0.00001);
  assert.equal(Math.abs(y[0]), 0);
  assert.equal(Math.abs(y.at(-1)), 0);
  assert.deepEqual(singSpectrum(f, n, 20), y);
  assert.ok(singSpectrum(control([15600, 0.3]), n).every(x => x === 0));
});

test("a reassigned partial fades to silence between unrelated frequencies", () => {
  const f = control([220, 0.4]);
  for (let i = 101; i < rows; i++) f[i * width] = 6100;
  const y = singSpectrum(f, n);
  assert.equal(Math.abs(y[12060]), 0);
  assert.ok(y.subarray(12000, 12040).some(x => Math.abs(x) > 0.1));
  assert.ok(y.subarray(12080, 12120).some(x => Math.abs(x) > 0.1));
  const bend = control([220, 0.3]);
  for (let i = 0; i < rows; i++) bend[i * width] = 10600 + i * 10;
  assert.ok(singSpectrum(bend, n).slice(-600).every(x => x === 0));
});

test("short noise envelopes keep silence around a burst and follow the seed", () => {
  const f = control([]);
  f[90 * width + 2 * partials + 12] = 0.18;
  const y = singSpectrum(f, n, 2);
  assert.deepEqual(singSpectrum(f, n, 2), y);
  assert.notDeepEqual(singSpectrum(f, n, 8), y);
  assert.ok(y.subarray(0, 89 * 120).every(x => x === 0));
  assert.ok(y.subarray(91 * 120).every(x => x === 0));
  assert.ok(y.some(x => Math.abs(x) > 0.12));
  const loud = control(Array.from({length: partials}, () => [230, 1]).flat(), 1);
  assert.ok(singSpectrum(loud, n - 1).every(x => Math.abs(x) <= 1));
});

test("malformed spectrum rows are rejected before synthesis", () => {
  const f = control([200, .2]);
  for (const k of [0, 1, 42]) {
    const copy = f.slice();
    for (const x of [Infinity, NaN, -1, k === 0 ? 48001 : 1.01]) {
      copy[k] = x;
      assert.throws(() => singSpectrum(copy, n), /frequency/);
    }
  }
  for (const k of [0, .5, n + 1, 720001])
    assert.throws(() => singSpectrum(f, k), /5 ms/);
  assert.throws(() => singSpectrum(f.slice(1), n), /5 ms/);
  assert.throws(() => singSpectrum(f, n, 1.5), /5 ms/);
});
