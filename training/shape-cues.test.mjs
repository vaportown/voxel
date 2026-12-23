import test from "node:test";
import assert from "node:assert/strict";
import { cues, emphasize } from "./shape-cues.mjs";

function run(cfg, pause = false) {
  const phones = [
    { symbol: "p", start: 0, end: .01 },
    { symbol: "p", start: .01, end: .02, burst: true },
    { symbol: "l", start: .02, end: .03 },
    { symbol: "ɑ", start: .03, end: .09 },
    { symbol: "s", start: .09, end: .1 },
  ];
  const rows = Array.from({ length: 10 }, (_, i) => new Float32Array(40).fill(i < 3 ? -58 : -36));
  const inputs = rows.map((_, i) => !pause || i !== 2);
  emphasize(phones, inputs, rows, cfg);
  return rows;
}

test("the release and liquid settings use separate bands and spare strong consonants", () => {
  const a = run(cues.h0), b = run(cues.h1), both = run(cues.h2);
  assert.equal(a[0][20], -58);
  assert.ok(a[1][28] > a[1][3] && a[1][3] > -58);
  assert.equal(a[2][17], -58);
  assert.equal(b[1][28], -58);
  assert.ok(b[2][17] > b[2][0] && b[2][17] > b[2][38]);
  assert.deepEqual(both[1], a[1]);
  assert.deepEqual(both[2], b[2]);
  assert.equal(both[9][30], -36);
});

test("vowel dips decay at the boundary and never cross a pause", () => {
  const a = run(cues.h3), b = run(cues.h3, true);
  assert.ok(a[3][5] < a[4][5] && a[4][5] < a[5][5]);
  assert.equal(a[6][5], -36);
  assert.equal(b[1][27], -58);
  assert.equal(b[2][17], -58);
  assert.equal(b[3][5], -36);
  assert.throws(() => emphasize([], [], [null], cues.h1), /matching/);
});
