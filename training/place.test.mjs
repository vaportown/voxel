import assert from "node:assert/strict";
import test from "node:test";
import { frames } from "../contour.mjs";
import { plan } from "../plan.mjs";
import { power } from "./phase-blend.mjs";
import { distinguish, place } from "./place.mjs";

const syllable = (ipa, onset = 0, coda = 0) =>
  [58, .24, ipa, { onset, coda, pitch: [57, 58, 59], gain: 1 }];
const line = [syllable("tɪp", .05, .07), syllable("i"), [null, .08, ""],
  syllable("kɑm", .07, .06), syllable("pɹaʊd", .08, .06)];
const score = plan(line, .1);
const count = Math.ceil(score.seconds * 100) + 1;
const rows = Array.from({ length: count }, () => new Float32Array(40).fill(-52));
const predict = inputs => inputs.map(x => x && Float32Array.from(rows[0], (_, k) => k < 20 ? -41 : -60));
const trial = mode => distinguish(line, score, rows, mode, predict);

test("a single foil pass swaps the stop features on the original speech clock", () => {
  const copy = structuredClone(line);
  const other = [syllable("tɪk", .05, .07), line[1], line[2],
    syllable("pɑm", .07, .06), syllable("kɹaʊd", .08, .06)];
  let calls = 0;
  distinguish(line, score, rows, place.pc2, inputs => {
    calls++;
    assert.deepEqual(inputs, [...frames(other, count, .1, plan(other, .1), 4)]);
    return predict(inputs);
  });
  assert.equal(calls, 1);
  assert.deepEqual(line, copy);
  assert.deepEqual(score, plan(copy, .1));
});

test("vowel approach, onset, and release have independent, bounded effects", () => {
  const [vowels, releases, both] = [place.pc0, place.pc1, place.pc2].map(trial);
  const changed = new Set();
  for (const [i, row] of rows.entries()) {
    const t = i * .01;
    const p = score.phones.find(p => t >= p.start && t < p.end);
    const edge = (p?.symbol === "ɪ" && p.end - t < .04 - 1e-9) || (p?.symbol === "ɑ" && t - p.start < .04 - 1e-9);
    const burst = !!p?.burst && ["p", "k"].includes(p.symbol);
    assert.equal(vowels[i] !== row, edge, "frame " + i);
    assert.equal(releases[i] !== row, burst);
    assert.deepEqual(both[i], edge ? vowels[i] : releases[i]);
    if (!edge && !burst) continue;
    changed.add(p.symbol);
    assert.ok(Math.abs(power(both[i]) / power(row) - 1) < 2e-6);
    assert.ok(both[i][0] < -52 && both[i][39] > -52);
    assert.ok(both[i].every(db => Math.abs(db + 52) <= 6));
  }
  assert.deepEqual(changed, new Set(["ɪ", "ɑ", "p", "k"]));
  assert.ok(rows.every(row => row.every(db => db === -52)));
});

test("ignore level alone, skip unrelated lines, and reject missing frames or bands", () => {
  const unrelated = [syllable("ɑ")];
  assert.equal(distinguish(unrelated, plan(unrelated), rows, place.pc2, assert.fail), rows);
  const run = fn => distinguish(line, score, rows, place.pc2, fn);
  assert.deepEqual(run(() => rows.map(r => r.map(v => v + 6))), rows);
  assert.throws(() => run(() => []), /Mismatched/);
  assert.throws(() => run(() => rows.map(() => [NaN])), /40 active/);
});
