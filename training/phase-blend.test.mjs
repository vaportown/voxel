import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { blend, blends, power } from "./phase-blend.mjs";

function fixture() {
  const note = [60, 0.3, "taɪp", {
    pitch: [60, 60, 60], onset: 0.06, coda: 0.08, gain: 1,
  }];
  const source = { score: plan([note, [null, 0.1, ""], note], 0) };
  const inputs = Array.from({ length: 70 }, (_, i) => i >= 30 && i < 40 ? null : {});
  const previous = inputs.map((x) => new Float32Array(40).fill(x ? -50 : -120));
  const rows = inputs.map((x, i) => Float32Array.from({ length: 40 }, (_, j) =>
    x ? -48 + 5 * Math.sin(j * 0.85 + i * 1.2) : -120));
  const apply = (name) => blend(source, inputs, rows, previous, blends[name]);
  return { source, inputs, previous, rows, apply };
}

test("ten distinct blends keep consonants, the 15 ms margin and the rest intact", () => {
  const { previous, rows, apply } = fixture();
  const before = structuredClone([previous, rows]);
  const outputs = new Set();
  for (const name of Object.keys(blends)) {
    const result = apply(name);
    outputs.add(JSON.stringify(result));
    assert.equal(result.length, rows.length);
    for (const [i, row] of result.entries()) {
      assert.notEqual(row, previous[i]);
      assert.notEqual(row, rows[i]);
      if (i % 40 < 8 || i % 40 > 20) assert.deepEqual(row, previous[i]);
      else if (name !== "b0")
        assert.ok(Math.abs(power(row) / power(previous[i]) - 1) < 1e-6, name);
    }
  }
  assert.equal(outputs.size, 10);
  assert.deepEqual([previous, rows], before);
});

test("one crossfade spans the diphthong and the two margins vary independently", () => {
  const { previous, rows, apply } = fixture();
  for (const i of [14, 15, 16, 17]) assert.deepEqual(apply("b0")[i], rows[i]);
  assert.deepEqual(apply("b2")[9], previous[9]);
  assert.deepEqual(apply("b3")[9], apply("b1")[9]);
  assert.deepEqual(apply("b3")[19], previous[19]);
  assert.deepEqual(apply("b2")[19], apply("b1")[19]);
});

test("temporal controls reduce or increase a single band excursion without shifting it", () => {
  const { previous, rows, apply } = fixture();
  rows.forEach((r, i) => r.set(previous[i]));
  rows[12][20] += 6;
  const contrast = (name, i) => {
    const row = apply(name)[i];
    return row[20] - row[19];
  };
  assert.ok(Math.abs(contrast("b6", 12) - 3) < 1e-5);
  assert.ok(Math.abs(contrast("b7", 12) - 8.1) < 1e-5);
  for (const name of ["b6", "b7"]) {
    assert.equal(contrast(name, 11), contrast(name, 13));
    assert.equal(contrast(name, 52), 0);
  }
});

test("equal predictors leave every frame unchanged and lengths must match", () => {
  const { source, inputs, previous } = fixture();
  for (const settings of Object.values(blends))
    assert.deepEqual(blend(source, inputs, previous, previous, settings), previous);
  assert.throws(() => blend(source, inputs, [], previous, blends.b0), /matched/);
});

test("complementary masks recover the d2 spectral shape after removing level", () => {
  const { rows, previous, apply } = fixture();
  for (const [left, right] of [["b4", "b5"], ["b8", "b9"]]) {
    const a = apply(left)[14], b = apply(right)[14];
    const residual = (j) => a[j] + b[j] - previous[14][j] - rows[14][j];
    for (let j = 1; j < 40; j++) assert.ok(Math.abs(residual(j) - residual(0)) < 2e-5);
  }
});
