import test from "node:test";
import assert from "node:assert/strict";
import { edges, focus } from "./shape-edge.mjs";

const row = db => Float32Array.from({ length: 40 }, (_, i) => db - i);
const inputs = Array(32).fill(true);

test("the four gates restore closures, releases, and sonorants by class", () => {
  assert.deepEqual(Object.keys(edges), ["eg0", "eg1", "eg2", "eg3"]);
  assert.deepEqual(Object.values(edges).map(x => x.backup), ["m4", "n5", "n5", "n5"]);
  const phones = [
    { symbol: "ɑ", start: 0, end: .06 },
    { symbol: "t", start: .06, end: .09 },
    { symbol: "t", start: .09, end: .11, burst: true },
    { symbol: "i", start: .11, end: .21 },
    { symbol: "w", start: .21, end: .26 },
    { symbol: "n", start: .26, end: .32, syllabic: true },
  ];
  for (const [name, config] of Object.entries(edges)) {
    const tuned = inputs.map(() => row(-40)), backup = inputs.map(() => row(-20));
    focus(phones, inputs, tuned, backup, config);
    for (const i of [6, 8, 9, 10]) assert.deepEqual(tuned[i], row(name === "eg3" ? -40 : -20));
    assert.deepEqual(tuned[23], row(["eg2", "eg3"].includes(name) ? -20 : -40));
    for (const i of [0, 16, 31]) assert.deepEqual(tuned[i], row(-40));
    if (name !== "eg3") {
      assert.ok(-40 < tuned[4][0] && tuned[4][0] < tuned[5][0] && tuned[5][0] < -20);
      assert.deepEqual(tuned[4], tuned[13]);
      assert.notEqual(tuned[6], backup[6]);
    }
    assert.deepEqual(backup, inputs.map(() => row(-20)));
  }
});

test("the fade stops at score breaks, short gaps, and inactive frames", () => {
  const phones = [
    { symbol: "ɑ", start: 0, end: .05, linked: false },
    { symbol: "s", start: .05, end: .092 },
    { symbol: "ɑ", start: .096, end: .25 },
  ];
  const active = inputs.slice();
  active[7] = null;
  const tuned = inputs.map(() => row(-40)), backup = inputs.map(() => row(-20));
  focus(phones, active, tuned, backup, edges.eg2);
  for (const i of [4, 7, 10]) assert.deepEqual(tuned[i], row(-40));
  for (const i of [5, 9]) assert.deepEqual(tuned[i], row(-20));
  assert.throws(() => focus(phones, active, tuned, [], edges.eg2), /matching/);
});
