import assert from "node:assert/strict";
import test from "node:test";
import { power } from "./phase-blend.mjs";
import { clarity, enhance } from "./shape-contrast.mjs";

const flat = (value) => new Float32Array(40).fill(value);

test("all seven settings preserve frame power and stay within the gain and output limits", () => {
  const edge = flat(-110);
  edge[3] = -2;
  edge[4] = 0;
  edge[5] = -15;
  const rows = [flat(-110), edge, flat(-35), flat(0), flat(-120), flat(-73)];
  const saved = rows.map(r => r.slice());
  const inputs = [1, 1, 1, 1, null, 1];
  assert.deepEqual(Object.keys(clarity), Array.from({ length: 7 }, (_, i) => "y" + i));
  for (const cfg of Object.values(clarity)) {
    const result = enhance(inputs, rows, cfg);
    assert.deepEqual(result[4], rows[4]);
    assert.deepEqual(result[5], rows[5]);
    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(power(result[i]) / power(rows[i]) - 1) < 1e-5);
      assert.ok(result[i].every((v, k) =>
        v >= -110 && v <= 0 && Math.abs(v - rows[i][k]) <= cfg.cap + 1e-5));
    }
  }
  assert.deepEqual(rows, saved);
  assert.throws(() => enhance([], rows, clarity.y0), /matching/);
  assert.throws(() => enhance([1], [[0]], clarity.y2), /40 active/);
});

test("distinguish local peaks, wider neighborhoods, and relative changes", () => {
  const rows = Array.from({ length: 13 }, (_, i) =>
    Float32Array.from({ length: 40 }, (_, k) => -48 + 1.6 * Math.cos(i + k / 2)));
  rows[6][15] += 2;
  rows[10].fill(-90);
  rows[10][15] += 8;
  const inputs = rows.map(() => 1);
  const results = new Set();
  for (const cfg of Object.values(clarity)) {
    const adjusted = enhance(inputs, rows, cfg);
    assert.ok(adjusted[6][15] - adjusted[6][14] > rows[6][15] - rows[6][14]);
    results.add(adjusted[6].join() + "/" + adjusted[10].join());
  }
  assert.equal(results.size, 7);
  const quiet = flat(-75);
  quiet[10] += 8;
  const loud = flat(-25);
  const change = [loud, quiet, loud];
  const relative = enhance([1, 1, 1], change, clarity.y6);
  const absolute = enhance([1, 1, 1], change, clarity.y2);
  assert.ok(relative[1][10] > absolute[1][10]);
});
