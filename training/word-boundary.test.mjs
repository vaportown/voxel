import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { applyBoundary, boundary } from "./word-boundary.mjs";

const phones = symbol => [
  { start: 0, end: .04, symbol, linked: true },
  { start: .04, end: .06, symbol, burst: true, linked: true },
  { start: .06, end: .1, symbol: "i", voice: 1 },
];
const flat = db => new Float32Array(40).fill(db);
const rows = Array.from({ length: 10 }, () => flat(-45));
const active = rows.map(() => true);

function conserved(before, after) {
  assert.equal(after.length, before.length);
  const sum = (array, k) => array.reduce((s, row) => s + 10 ** (row[k] / 10), 0);
  for (let k = 0; k < 40; k++)
    assert.ok(Math.abs(sum(after, k) / sum(before, k) - 1) < 3e-6);
}

test("release and onset corrections are independent on the 10 ms clock", () => {
  assert.deepEqual(Object.keys(boundary), ["wb0", "wb1", "wb2", "wb3"]);
  const [release, onset, both, strong] = Object.values(boundary).map(config =>
    applyBoundary(phones("t"), active, rows, config));
  assert.ok(release[3][30] < release[2][30] && release[2][30] < -45);
  assert.ok(release[4][30] > release[5][30] && release[5][30] > -45);
  assert.ok(onset[5][4] < -45 && onset[6][4] > -45);
  for (const i of rows.keys()) {
    assert.equal(release[i][4], -45);
    assert.equal(onset[i][30], -45);
    assert.equal(both[i][4], onset[i][4]);
    assert.equal(both[i][30], release[i][30]);
  }
  assert.ok(strong[3][30] < both[3][30] && strong[6][4] > both[6][4]);
  for (const output of [release, onset, both, strong]) conserved(rows, output);
  assert.ok(rows.every(row => row.every(db => db === -45)));
});

test("voiced stops retain closure bass and advance voicing within the next phone", () => {
  for (const stop of ["b", "d", "ɡ"]) {
    const result = applyBoundary(phones(stop), active, rows, boundary.wb3);
    for (let i = 0; i < 6; i++) assert.equal(result[i][3], -45);
    assert.ok(result[6][3] > -45 && result[7][3] < -45);
    assert.deepEqual(result.slice(8), rows.slice(8));
    conserved(rows, result);
  }
});

test("damped bursts, absent frames, rests, and breaks block transfers", () => {
  for (const patch of [{ linked: false }, { end: .059 }, { damped: true }]) {
    const sequence = phones("k");
    Object.assign(sequence[1], patch);
    assert.deepEqual(applyBoundary(sequence, active, rows, boundary.wb1), rows);
    if (patch.damped) assert.deepEqual(applyBoundary(sequence, active, rows, boundary.wb0), rows);
  }
  for (const i of [3, 4, 5, 6]) {
    const inputs = active.slice();
    inputs[i] = null;
    const sample = rows.slice();
    sample[i] = flat(-120);
    assert.deepEqual(applyBoundary(phones("p"), inputs, sample, i < 5 ? boundary.wb0 : boundary.wb1), sample);
  }
});

test("planned speech preserves per-band power and prediction limits", () => {
  const score = plan(speech("Please put the box on the table.").line);
  const inputs = Array(Math.ceil(score.seconds * 100)).fill(true);
  const sample = inputs.map((_, i) => flat(-50).map((_, j) => [-110, -92, -39, -1, 0][(i+j)%5]));
  const variants = new Set();
  for (const config of Object.values(boundary)) {
    const out = applyBoundary(score.phones, inputs, sample, config);
    conserved(sample, out);
    assert.ok(out.every((row, i) => row.every((v, k) =>
      v >= -110 && v <= 0 && v - sample[i][k] < 3.011)));
    variants.add(out.join());
  }
  assert.equal(variants.size, 4);
  assert.throws(() => applyBoundary([], [], rows, boundary.wb1), /matching/);
  assert.throws(() => applyBoundary([], active, rows, { release: NaN, onset: .4 }), /fractions/);
  const bad = rows.slice();
  bad[4] = flat(NaN);
  assert.throws(() => applyBoundary(phones("t"), active, bad, boundary.wb0), /40 active/);
});
