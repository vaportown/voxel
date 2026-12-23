import assert from "node:assert/strict";
import test from "node:test";
import { clocks, cross } from "./shape-oracle.mjs";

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
