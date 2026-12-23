import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { power } from "./phase-blend.mjs";
import { logits, gradient, guide, guidance } from "./phone-guide.mjs";

const model = JSON.parse(readFileSync(new URL("phone-map.json", import.meta.url)));
const input = n => {
  const x = new Float32Array(376);
  x[80+n] = 2;
  return x;
};
const features = [input(17), input(23), input(4), null, input(7)];
const rows = features.map((_, i) => Float64Array.from({ length: 40 }, (_, k) => -60 + 8*Math.cos(i + k/6)));

test("the static and motion gradients match numerical differences across a gap", () => {
  const sums = () => {
    let total = 0;
    for (const i of [0, 1, 2, 4]) {
      const s = logits(model, rows[i], rows[i === 4 ? i : 0], rows[i === 4 ? i : 2]);
      total += s[model.classes.indexOf(features[i].indexOf(2)-80)] - Math.log(s.reduce((a,b) => a + Math.exp(b), 0));
    }
    return total;
  };
  const d = gradient(features, rows, model, true);
  for (const i of [0,1,2,3,4]) {
    const previous = rows[i][13];
    rows[i][13] = previous + .0001;
    const hi = sums();
    rows[i][13] = previous - .0001;
    const lo = sums();
    rows[i][13] = previous;
    assert.ok(Math.abs((hi-lo)/.0002 - d[i][13]) < 1e-7);
  }
});

test("phone guidance preserves frame power, rests and unknown classes", () => {
  for (const params of Object.values(guidance)) {
    const corrected = guide(features, rows, model, params);
    assert.notDeepEqual(corrected[0], rows[0]);
    assert.equal(corrected[3], rows[3]);
    if (!params.vowels) assert.equal(corrected[4], rows[4]);
    for (const [i,row] of corrected.entries()) {
      assert.ok(row.every((v,k) => Math.abs(v-rows[i][k]) < 4.0001));
      assert.ok(Math.abs(1-power(row)/power(rows[i])) < 1e-5);
    }
  }
  assert.equal(guide([input(8)], [rows[0]], model, guidance.ph2)[0], rows[0]);
  assert.throws(() => gradient([input(0)], [rows[0]], model, true));
});
