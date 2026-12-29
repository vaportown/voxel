import assert from "node:assert/strict";
import test from "node:test";
import { noiseFilter, singSpectrum, spectrumWidth as width, partials } from "../harmonics.mjs";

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

test("measured breath fills the upper band at the same RMS and keeps lower formants quiet", () => {
  // Average 40 ms Hann windows at several points inside and outside
  // the band. A narrow resonance near the center can pass an RMS test.
  function energy(y, hz) {
    let total = 0;
    for (let start = 240; start + 960 < y.length; start += 960) {
      let a = 0, b = 0;
      for (let i = 0; i < 960; i++) {
        const sample = y[start + i] * (1 - Math.cos(i * 2 * Math.PI / 960));
        const w = 2 * Math.PI * hz * i / 24000;
        a += sample * Math.cos(w);
        b += sample * Math.sin(w);
      }
      total += a * a + b * b;
    }
    return total;
  }
  const f = control([]), options = { matchedNoise: true };
  for (let i = 0; i < rows; i++) f[i * width + 2 * partials + 18] = 0.1;
  const y = singSpectrum(f, n, 109, options);
  const original = singSpectrum(f, n, 109);
  const floor = energy(y, 10850);
  for (const hz of [10400, 11425]) {
    const power = energy(y, hz);
    assert.ok(power > 0.32 * floor && power < 3 * floor, String(hz));
  }
  assert.ok(energy(y, 4400) < 0.001 * floor);
  assert.deepEqual(y, singSpectrum(f, n, 109, options));
  assert.notDeepEqual(y, singSpectrum(f, n, 110, options));
  assert.deepEqual(original, singSpectrum(f, n, 109, { matchedNoise: false }));
  for (const index of [0, 4, 13, 15, 16, 17, 18]) {
    const data = control([]);
    for (let i = 0; i < rows; i++) data[i * width + 2 * partials + index] = 0.1;
    const pcm = singSpectrum(data, n, 109, options);
    const rms = Math.sqrt(pcm.reduce((v, x) => v + x * x, 0) / pcm.length);
    assert.ok(Math.abs(rms - 0.1) < 0.013, String(rms));
  }
});

test("changing the noise filter preserves pitched partials, rests, and short bursts", () => {
  const f = control([443, 0.17]), options = { matchedNoise: true };
  assert.deepEqual(singSpectrum(f, n, 2, options), singSpectrum(f, n, 2));
  const burst = control([]);
  burst[90 * width + 2 * partials + 16] = 0.24;
  const y = singSpectrum(burst, n - 1, 6, options);
  assert.ok(y.subarray(0, 89 * 120).every(x => x === 0));
  assert.ok(y.subarray(91 * 120).every(x => x === 0));
  assert.ok(y.some(x => Math.abs(x) > 0.2));
  assert.throws(() => singSpectrum(f, n, 1, { matchedNoise: "yes" }), /noise/);
});

test("noise filter state is local to the requested passband", () => {
  for (const [a, b] of [[0, 120], [110, 110], [120, 121], [9000, 12000], [NaN, 123], [24, Infinity]])
    assert.throws(() => noiseFilter(a, b), /noise band/);
  for (const [lo, hi] of [[10, 20], [24, 112], [275, 670], [7600, 11600], [11980, 11990]]) {
    const first = noiseFilter(lo, hi), second = noiseFilter(lo, hi);
    let total = 0;
    for (let i = 0; i < n; i++) total += first(i ? 0 : 1) ** 2;
    // White excitation has variance 1/3, so impulse energy must be 3.
    assert.ok(Math.abs(total - 3) < 0.001, String(total));
    assert.equal(second(0), 0);
  }
});
