import assert from "node:assert/strict";
import test from "node:test";
import { clocks, cross, swap } from "./shape-oracle.mjs";
import { power } from "./phase-blend.mjs";
import { distribute } from "./phase-filter.mjs";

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
