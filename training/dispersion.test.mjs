import assert from "node:assert/strict";
import test from "node:test";
import { rate } from "../tract.mjs";
import { applyDispersion, dispersion } from "./dispersion.mjs";

const tau = 2 * Math.PI;
const speech = { speech: {} };
const phone = { symbol: "a", start: .04, end: .36, group: speech };
const energy = x => x.reduce((sum, v) => sum + v * v, 0);
const clock = glide => Float64Array.from({ length: .4 * rate }, (_, i) =>
  200 * (i / rate) + glide * (i / rate) ** 2);
const tone = t => .23 * Math.cos(tau * t + .6);
function signal(cycles) {
  return Float32Array.from(cycles, (t, i) => tone(t)
    + .1 * Math.sin(2 * tau * t) + .09 * Math.cos(5 * tau * t + .6 * Math.sin(tau * 55 * i / rate)));
}
function harmonic(x, cycles, h, start = 0, end = x.length) {
  let re = 0, im = 0;
  for (let i = start; i < end; i++) {
    re += x[i] * Math.cos(tau * h * cycles[i]);
    im -= x[i] * Math.sin(tau * h * cycles[i]);
  }
  return [re, im].map(v => v * 2 / (end - start));
}

test("all settings preserve vowel power and H1 during a glide, with no edge or rest leakage", () => {
  const cycles = clock(90), saved = cycles.slice();
  const x = signal(cycles);
  x.fill(0, 0, 960);
  x.fill(0, 8640);
  const outputs = [];
  for (const config of Object.values(dispersion)) {
    const pcm = x.slice();
    assert.equal(applyDispersion(pcm, cycles, [phone], config), pcm);
    assert.ok(pcm.every(x => Math.abs(x) < 1));
    assert.deepEqual(pcm.slice(0, 1320), x.slice(0, 1320));
    assert.deepEqual(pcm.slice(8280), x.slice(8280));
    assert.ok(Math.abs(energy(pcm) / energy(x) - 1) < 1e-7);
    const difference = pcm.map((y, i) => y - x[i]);
    assert.ok(Math.hypot(...harmonic(difference, cycles, 1)) < 1e-7);
    assert.ok(energy(difference) > .01);
    for (const earlier of outputs) assert.notDeepEqual(pcm, earlier);
    outputs.push(pcm);
  }
  assert.deepEqual(cycles, saved);
});

test("phase smoothing reduces H5 fluctuation while seeded rotations are repeatable", () => {
  const cycles = clock(0), x = signal(cycles);
  function fluctuation(pcm) {
    let sum = 0;
    for (let i = 1680; i < 7920; i += 120) {
      const [re, im] = harmonic(pcm, cycles, 5, i, i + 120);
      sum += Math.atan2(im, re) ** 2;
    }
    return sum;
  }
  const run = config => applyDispersion(x.slice(), cycles, [phone], config);
  const { pd0, pd4, pd5 } = dispersion;
  assert.ok(fluctuation(run(pd5)) < fluctuation(run(pd4)));
  assert.ok(fluctuation(run(pd4)) < fluctuation(x));
  assert.deepEqual(run(pd0), run(pd0));
  assert.notDeepEqual(run(pd0), run({ ...pd0, seed: 12 }));
  assert.deepEqual(run({ ...pd0, radians: 0 }), x);
});

test("skip unsupported gestures, singing, short vowels, silence, H1 alone, and invalid clocks", () => {
  const cycles = clock(0), x = signal(cycles);
  const config = dispersion.pd1;
  for (const patch of [
    { symbol: "s" }, { symbol: "ɜ" }, { nasal: true }, { group: {} }, { end: .08 },
  ]) assert.deepEqual(applyDispersion(x.slice(), cycles, [{ ...phone, ...patch }], config), x);
  for (const input of [new Float32Array(x.length), Float32Array.from(cycles, tone)])
    assert.deepEqual(applyDispersion(input.slice(), cycles, [phone], config), input);
  const invalid = cycles.slice();
  invalid[4000] = NaN;
  assert.deepEqual(applyDispersion(x.slice(), invalid, [phone], config), x);
  assert.throws(() => applyDispersion(x, [], [phone], config));
  assert.throws(() => applyDispersion(x, cycles, [phone], { ...config, first: 1 }));
  assert.throws(() => applyDispersion(x, cycles, [phone], { ...config, radians: NaN }));
});

test("phase edits stay continuous across pitch-synchronous window boundaries", () => {
  const cycles = clock(0);
  const x = Float32Array.from(cycles, t =>
    .2 * Math.cos(tau * t) + .15 * Math.sin(2 * tau * t));
  const y = applyDispersion(x.slice(), cycles, [phone], dispersion.pd1);
  const start = Math.ceil((phone.start + .015) * rate);
  const period = rate / 200;
  let edge = 0, interior = 0;
  for (let i = start + 1; i < y.length; i++) {
    const step = Math.abs((y[i] - x[i]) - (y[i - 1] - x[i - 1]));
    const position = (i - start) % period;
    if (position <= 1 || position === period - 1) edge = Math.max(edge, step);
    else interior = Math.max(interior, step);
  }
  assert.ok(interior > 1e-4);
  assert.ok(edge <= 1.2 * interior, `edge ${edge}, interior ${interior}`);
});
