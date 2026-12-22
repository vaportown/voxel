import assert from "node:assert/strict";
import test from "node:test";
import { analyze, reconstruct } from "../trajectory.mjs";

const tone = (hz, length) => Float32Array.from({ length },
  (_, i) => 0.18 * Math.cos(2 * Math.PI * i * hz / 24000));
const rms = x => Math.sqrt(x.reduce((sum, v) => sum + v * v, 0) / x.length);

test("centered frames locate a tone on the mel scale and track absolute amplitude", () => {
  const x = tone(750, 1201);
  const frames = analyze(x);
  assert.equal(frames.length, 6);
  assert.ok(frames.every(f => f instanceof Float32Array && f.length === 40));
  const f = frames[2], peak = f.indexOf(Math.max(...f));
  const expected = 39 * Math.log1p(750 / 700) / Math.log1p(10000 / 700);
  assert.ok(Math.abs(peak - expected) < 1);
  const half = analyze(x.map(v => v / 2))[2];
  assert.ok(Math.abs(f[peak] - half[peak] - 6.0206) < 0.001);
});

test("overlap-add preserves both endpoints and bypass preserves every sample", () => {
  for (const n of [1, 239, 720, 961]) {
    const pcm = tone(937.5, n);
    const frames = analyze(pcm);
    assert.deepEqual(reconstruct(pcm, frames, 0), pcm);
    const out = reconstruct(pcm, frames);
    assert.equal(out.length, n);
    assert.ok(out.every((v, i) => Math.abs(v - pcm[i]) < 0.003));
  }
});

test("log interpolation applies half the requested dB change", () => {
  const x = tone(375, 1440);
  const target = analyze(x.map(v => v / 4));
  const out = reconstruct(x, target, 0.5);
  assert.ok(Math.abs(rms(out) / rms(x) - 0.5) < 0.002);
});

test("silence is exact, missing excitation is deterministic, loud output is bounded", () => {
  const x = tone(1800, 961);
  const zero = new Float32Array(x.length);
  assert.deepEqual(reconstruct(x, analyze(zero)), zero);
  const fill = reconstruct(zero, analyze(x));
  assert.ok(rms(fill) > 0.001);
  assert.deepEqual(fill, reconstruct(zero, analyze(x)));
  const loud = reconstruct(x, analyze(x.map(v => v * 25)));
  assert.ok(loud.every(v => Math.abs(v) <= 1));
  assert.ok(loud.some(v => Math.abs(v) > 0.9));
});

test("reject misaligned and nonfinite controls", () => {
  const x = tone(330, 10);
  assert.throws(() => reconstruct(x, []), /240/);
  assert.throws(() => reconstruct(x, [new Float32Array(39)]), /40/);
  assert.throws(() => reconstruct(x, [new Float32Array(40).fill(NaN)]), /finite/);
  assert.throws(() => reconstruct(x, [], 1.1), /amount/);
  assert.throws(() => analyze(Float32Array.of(NaN)), /finite/);
});
