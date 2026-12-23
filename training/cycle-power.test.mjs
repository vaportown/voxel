import assert from "node:assert/strict";
import test from "node:test";
import { transitionDimensions } from "../contour.mjs";
import { periodicDimensions } from "./cycle-features.mjs";
import { applyCycle, cycle, cyclePower, predictPeriodicity } from "./cycle-power.mjs";
import { splitPower } from "./shape-source.mjs";

const frame = () => {
  const x = new Float32Array(transitionDimensions);
  x[83] = 2;
  x[206] = 1;
  return x;
};
function constant(probabilities) {
  return {
    w1: [Array(periodicDimensions).fill(0)], b1: [0],
    w2: probabilities.map(() => [0]), b2: probabilities.map(p => Math.log(p / (1 - p))),
  };
}
const power = db => 10 ** (db / 10);

test("folded affine weights use phonetic inputs, tanh, then one sigmoid per band", () => {
  const net = constant([.5, .5, .5, .5]);
  net.w1[0][3] = 2;
  net.w1[0][46] = -.5;
  net.b1[0] = -.75;
  net.w2 = [[-1], [0], [1], [3]];
  net.b2 = [0, .2, .1, -.1];
  const x = frame(), saved = x.slice();
  const p = predictPeriodicity(x, net);
  for (const [k, [w]] of net.w2.entries())
    assert.ok(Math.abs(p[k] - 1 / (1 + Math.exp(-w * Math.tanh(.75) - net.b2[k]))) < 1e-12);
  assert.deepEqual(x, saved);
});

test("periodicity moves only available tone into noise in the intended bands", () => {
  const net = constant([.1, .3, .6, .9]);
  const tone = new Float32Array(40).fill(-30), air = new Float32Array(40).fill(-120);
  cyclePower(tone, air, frame(), { blend: .5, floor: .2, net });
  const seen = new Set();
  for (let j = 0; j < 40; j++) {
    const hz = 700 * Math.expm1(j * Math.log1p(10000 / 700) / 39);
    const expected = hz < 1000 ? .6 : hz < 3000 ? .65 : hz < 6000 ? .8 : .95;
    seen.add(expected);
    assert.ok(Math.abs(power(tone[j]) / .001 - expected) < 1e-6);
    assert.ok(Math.abs(power(tone[j]) + power(air[j]) - (.001 + 1e-12)) < 1e-9);
  }
  assert.equal(seen.size, 4);
});

test("breath remains monotone and each band retains its original combined power", () => {
  const x = frame(), config = { blend: .7, floor: .15, net: constant([.9, .7, .4, .2]) };
  const target = new Float32Array(40).fill(-24);
  const results = [.1, .6].map(breath => {
    const [tone, air] = splitPower(target, 1, breath, 4400);
    const original = tone.slice();
    cyclePower(tone, air, x, config);
    for (let j = 0; j < 40; j++) {
      assert.ok(tone[j] <= original[j]);
      assert.ok(Math.abs((power(tone[j]) + power(air[j])) / power(target[j]) - 1) < 1e-6);
    }
    return air;
  });
  assert.ok(results[1].every((v, j) => v > results[0][j]));
});

test("rests, unvoiced frames, bypass, and silence stay intact", () => {
  const tone = new Float32Array(40).fill(-29), air = new Float32Array(40).fill(-120);
  const original = [tone.slice(), air.slice()];
  const unvoiced = frame();
  unvoiced[206] = 0;
  const burst = frame();
  burst[205] = 1;
  for (const x of [null, unvoiced, burst]) cyclePower(tone, air, x, { blend: 1 });
  cyclePower(tone, air, frame(), { blend: 0 });
  assert.deepEqual([tone, air], original);
  const net = constant([.1, .2, .3, .4]);
  tone.fill(-120);
  cyclePower(tone, air, frame(), { blend: 1, net });
  assert.ok(tone.every(db => db === -120) && air.every(db => db === -120));
  for (const change of [{ blend: 2 }, { floor: .9 }, { net: { ...net, w2: [] } },
                         { net: { ...net, w1: [[0]] } }, { net: { ...net, b1: [NaN] } }])
    assert.throws(() => cyclePower(tone, air, frame(), { blend: .5, net, ...change }));
});

test("the fourth band and phone interiors can be excluded independently", () => {
  const x = frame(), net = constant([.5, .5, .5, .5]);
  x[202] = x[203] = 1;
  const run = (id, vowel) => {
    const tone = new Float32Array(40).fill(-24);
    applyCycle(tone, new Float32Array(40).fill(-120), x, vowel, { ...cycle[id], net });
    return tone;
  };
  assert.ok(run("cy4", true)[0] < -24);
  assert.equal(run("cy4", true)[39], -24);
  assert.ok(run("cy1", true)[39] < -24);
  assert.equal(run("cy6", false)[0], -24);
  assert.equal(run("cy7", true)[0], -24);
  assert.equal(run("cy8", true)[0], -24);
  x[202] = 0;
  assert.ok(run("cy8", true)[0] < -24);
});

test("restricting the mix to higher bands leaves the low bands identical", () => {
  const tone = new Float32Array(40).fill(-24), air = new Float32Array(40).fill(-120);
  const net = constant([.6, .5, .4, .3]);
  cyclePower(tone, air, frame(), { blend: .07, lowerBand: 2, net });
  for (let j = 0; j < 40; j++) {
    const hz = 700 * Math.expm1(j * Math.log1p(10000 / 700) / 39);
    assert.equal(tone[j] === -24, hz < 3000);
    assert.equal(air[j] === -120, hz < 3000);
  }
});
