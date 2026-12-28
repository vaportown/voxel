import assert from "node:assert/strict";
import test from "node:test";
import { clocks, cross, maskedCarriers, swap } from "./shape-oracle.mjs";
import { speechCarrier } from "../cpu/waveform.mjs";
import { power } from "./phase-blend.mjs";
import { distribute } from "./phase-filter.mjs";

test("voicing gates share level-matched noise and isolate voiced consonants", () => {
  const pcm = Float32Array.from({ length: 7200 }, (_, i) => .25 * Math.sin(i * Math.PI / 60));
  const phones = [
    { start: 0, end: .1, symbol: "s" }, { start: .1, end: .2, symbol: "l" },
    { start: .2, end: .3, symbol: "ɑ" },
  ];
  const phone = Array.from({ length: 60 }, (_, i) => i < 20 ? 0 : 200);
  const measured = phone.map(() => 0);
  const out = maskedCarriers(pcm, { phone, measured }, phones, 74);
  const { measuredNoise: noise, partialNoise: part, consonantNoise: cons } = out;
  const energy = a => a.reduce((s, v) => s + v * v, 0);
  for (const carrier of Object.values(out))
    assert.ok(Math.abs(energy(carrier) / energy(pcm) - 1) < .05);
  assert.deepEqual(out.phoneNoise.slice(0, 2100), noise.slice(0, 2100));
  assert.deepEqual(out.phoneNoise.slice(2400), pcm.slice(2400));
  assert.deepEqual(cons.slice(2400, 4500), noise.slice(2400, 4500));
  assert.deepEqual(cons.slice(0, 2100), pcm.slice(0, 2100));
  assert.deepEqual(cons.slice(4800), pcm.slice(4800));
  assert.ok(part.every((x, i) => Math.abs(x - Math.SQRT1_2 * (pcm[i] + noise[i])) < 1e-6));
  const same = maskedCarriers(pcm, { phone, measured: phone }, phones, 74);
  assert.deepEqual(same.phoneNoise, same.measuredNoise);
  assert.deepEqual(same.consonantNoise, pcm);
  assert.throws(() => maskedCarriers(pcm, { phone, measured: [] }, phones, 74), /5 ms/);
});

test("speech alone matches the phone mask through window edges and ring wraps", () => {
  for (const n of [0, 1, 2, 118, 119, 120, 121, 239, 240, 241, 255, 256, 257, 511, 4097, 65566]) {
    const pcm = Float32Array.from({ length: n }, (_, i) => i < 240 ? 0 : Math.sin(.3 * i) / 5);
    const saved = pcm.slice();
    const phone = Array.from({ length: Math.ceil(n / 120) }, (_, i) => i % 3 === 0 ? 0 : 1);
    for (const seed of [0, -19, 0x7fffffff]) {
      const reference = maskedCarriers(pcm, { phone, measured: phone }, [], seed).phoneNoise;
      const mixed = speechCarrier(pcm, phone, seed);
      assert.notEqual(mixed.buffer, pcm.buffer);
      assert.deepEqual(new Uint32Array(mixed.buffer), new Uint32Array(reference.buffer));
    }
    assert.deepEqual(pcm, saved);
    assert.throws(() => speechCarrier(pcm, [...phone, 0], 77), /5 ms/);
  }
});

test("separate teacher levels from shape and preserve the programmed carrier target", () => {
  const a = new Float32Array(40).fill(-60);
  const b = a.map((v, j) => v + (j === 8 ? 24 : 5));
  const predicted = distribute(a, 190, 1), saved = predicted.slice();
  const out = swap(a, predicted, b, 190, 190);
  for (const [name, row] of Object.entries(out)) {
    const target = ["level", "broadLevel", "full"].includes(name) ? b : predicted;
    assert.ok(Math.abs(power(row) / power(target) - 1) < 1e-6);
  }
  for (const [x, y] of [[predicted, out.level], [out.broad, out.broadLevel], [out.fullShape, b]])
    assert.ok(x.every((v, i) => Math.abs(v - y[i] - (x[0] - y[0])) < 2e-5));
  assert.deepEqual(out.full, b);
  assert.deepEqual(predicted, saved);
  const wide = swap(a, a, b, 190, 0).broad;
  assert.ok(wide[8] > wide[7] && wide[7] > wide[30] && wide[8] - wide[7] < 10);
  const same = swap(a, predicted, a.map(v => v + 10), 190, 190);
  assert.ok(predicted.every((v, i) => Math.abs(v - same.broad[i]) < 1e-5));
  const rest = a.map(() => -120);
  for (const row of Object.values(swap(undefined, rest, b, 190, 0))) assert.deepEqual(row, rest);
});

test("pitch follows the piecewise phone warp and shares the measured voicing mask", () => {
  const knots = [[.005, 0], [.015, .020], [.035, .03]];
  const track = { start: 0, step: .005, hz: [200, 210, 0, 230, 240, 250, 260] };
  const { measured, matched, phone } = clocks(knots, track, Array(8).fill(170),
    [0, 1, 1, 0, 1, 1, 1, 0]);
  assert.deepEqual(measured.slice(0, 4), [0, 200, 0, 240]);
  assert.equal(measured[5], 250);
  assert.equal(measured.at(-1), 0);
  assert.deepEqual(matched, measured.map(x => x && 170));
  assert.deepEqual(phone, [0, 170, 170, 0, 170, 170, 170, 0]);
  assert.throws(() => clocks(knots, { ...track, hz: [] }, [175], [1]), /voiced/);
});

test("holding either factor fixed gives identical controls", () => {
  const hz = Array(20).fill(160);
  const tracks = { measured: hz, matched: hz, phone: hz };
  const rows = Array.from({ length: 10 }, () => new Float32Array(40).fill(-45));
  const high = rows.map(r => r.map((v, i) => i > 25 ? v + 6 : v));
  const a = cross(2400, 421, tracks, rows, high);
  assert.deepEqual(a.predictedProgrammed, a.predictedMeasured);
  assert.deepEqual(a.teacherProgrammed, a.teacherMeasured);
  assert.deepEqual(a.phone, a.predictedProgrammed);
  assert.notDeepEqual(a.predictedProgrammed, a.teacherProgrammed);
  const b = cross(2400, 421, { ...tracks, measured: hz.map(() => 210) }, rows, rows);
  assert.deepEqual(b.predictedProgrammed, b.teacherProgrammed);
  assert.deepEqual(b.predictedMeasured, b.teacherMeasured);
  assert.notDeepEqual(b.predictedProgrammed, b.predictedMeasured);
});
