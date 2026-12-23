import assert from "node:assert/strict";
import test from "node:test";
import { shapeSource } from "./lab-source.mjs";

const layer = (input, output, bias) => ({
  w: Array.from({ length: output }, () => Array(input).fill(0)),
  b: Array(output).fill(bias),
});
const model = {
  harmonics: 3, filters: [[0.3, 1.2, 0.5]],
  basis: Array.from({ length: 4 }, () => Array(40).fill(0.1)),
  layers: [layer(60, 1, 0), layer(1, 4, 0), layer(60, 40, 0.5)],
};
function generate(phase, db) {
  const source = { rng: 9, excite: (v) => v };
  const input = new Float32Array(376);
  const row = new Float32Array(40).fill(db);
  shapeSource(source, [row, row, row, row], [null, input, input, null], model,
    { family: "excitation", phase, mix: 1 });
  return Float32Array.from({ length: 960 }, (_, i) => {
    source.position = i;
    source.phase = (i % 120) / 120;
    return source.excite(0);
  });
}

test("seeded excitation follows amplitude and phase and ends in silence", () => {
  const pcm = generate(0, -50);
  assert.deepEqual(pcm, generate(0, -50));
  assert.notDeepEqual(pcm, generate(1, -50));
  assert.ok(pcm.some((v) => Math.abs(v) > 0.001));
  assert.ok(pcm.subarray(720).every((v) => v === 0));
  assert.ok(generate(0, -70).every((v, i) => Math.abs(v - pcm[i] / 10) < 1e-8));
});

test("reconstruction retains gaps and uses the predicted correction", () => {
  const rows = [new Float32Array(40).fill(-120), new Float32Array(40).fill(-50)];
  shapeSource({}, rows, [null, new Float32Array(376)], model,
    { family: "differentiable", amount: 1, mix: 0 });
  assert.ok(rows[0].every((v) => v === -120));
  assert.ok(rows[1].every((v) => Math.abs(v + 50 - 8 * Math.tanh(0.5)) < 1e-5));
});
