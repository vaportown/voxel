import assert from "node:assert/strict";
import test from "node:test";
import { correct } from "./lab-predict.mjs";

const settings = { lag: 3, bias: 0, mix: 0, gain: 1, tilt: 0 };
const bands = (db) => new Float32Array(40).fill(db);
const x = () => new Float32Array(376);
function model() {
  const layers = [184 * 48, 48 * 80].map((size, i) => ({
    w: Array(size).fill(0), b: Array(i ? 80 : 48).fill(0),
  }));
  return { layers };
}

test("coarticulation stops at inactive frames and reads the original left neighbor", () => {
  const m = model();
  m.layers[0].w[104] = 1;
  m.layers[1].w[0] = 1;
  m.layers[1].b[0] = 0.1;
  const rows = [-40, -50, -120, -55].map(bands);
  correct(rows, [x(), x(), null, x()], m, settings);
  assert.equal(rows[0][0], -38);
  assert.ok(Math.abs(rows[1][0] - (-48 + 10 / (1 + Math.exp(-0.5)))) < 1e-5);
  assert.deepEqual(rows[2], bands(-120));
  assert.equal(rows[3][0], -53);
  assert.equal(rows[3][1], -55);
});

test("head extrapolation includes biases and caps changes at twelve dB", () => {
  const m = model();
  m.layers[1].b[40] = 0.1;
  m.layers[1].b[41] = -1;
  const rows = [bands(-60)];
  correct(rows, [x()], m, { ...settings, mix: 1.5 });
  assert.equal(rows[0][0], -57);
  assert.equal(rows[0][1], -72);
  assert.throws(() => correct(rows, [], m, settings), /inputs/);
});
