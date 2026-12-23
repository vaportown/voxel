import assert from "node:assert/strict";
import test from "node:test";
import { frames } from "../contour.mjs";
import { plan } from "../plan.mjs";
import { power } from "./phase-blend.mjs";
import { distinguish, place } from "./place.mjs";
import { predictWide } from "./phase-wide.mjs";
import { contrast, details } from "./phase-detail.mjs";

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
    const full = [...frames(other, count, .1, plan(other, .1), 4)];
    assert.equal(inputs.length, full.length);
    assert.ok(inputs.filter(Boolean).length < full.filter(Boolean).length);
    for (const [i, x] of inputs.entries()) if (x) assert.deepEqual(x, full[i]);
    return predict(inputs);
  });
  assert.equal(calls, 1);
  assert.deepEqual(line, copy);
  assert.deepEqual(score, plan(copy, .1));
});

test("vowel approach, onset, and release have independent, bounded effects", () => {
  const [vowels, releases, both] = [place.pc0, place.pc1, place.pc2].map(trial);
  const selected = trial(place.pc3);
  const changed = new Set();
  for (const [i, row] of rows.entries()) {
    const t = i * .01;
    const p = score.phones.find(p => t >= p.start && t < p.end);
    const edge = (p?.symbol === "ɪ" && p.end - t < .04 - 1e-9) || (p?.symbol === "ɑ" && t - p.start < .04 - 1e-9);
    const burst = !!p?.burst && ["p", "k"].includes(p.symbol);
    assert.equal(vowels[i] !== row, edge, "frame " + i);
    assert.equal(releases[i] !== row, burst);
    assert.deepEqual(both[i], edge ? vowels[i] : releases[i]);
    const codaEdge = edge && p.symbol === "ɪ";
    const onsetBurst = burst && ["k", "p"].includes(p.symbol) && p.group.onset.includes(p.symbol);
    assert.deepEqual(selected[i], codaEdge || onsetBurst ? both[i] : row);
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

test("the sparse and full foil agree through both 12-frame lags and four frames of motion", () => {
  // Route the furthest left and right prior differences into separate output bands.
  const layer = (n, m) => ({ w: new Float32Array(n * m), b: new Float32Array(m) });
  const layers = [layer(656, 128), layer(128, 96), layer(96, 40)];
  layers[0].w[576] = layers[0].w[656 + 616] = 1;
  layers[1].w[0] = layers[1].w[128 + 1] = 1;
  layers[2].w[0] = layers[2].w[96 + 1] = 1;
  const wide = predictWide({ layers, lags: [2, 6, 12] });
  const predictFoil = inputs => {
    const prior = inputs.map((x, i) => new Float32Array(40).fill(x ? -70 + i * .2 : -120));
    return contrast(inputs, wide(inputs, prior, 1), details.m4);
  };

  const a = syllable("a"), gap = [null, .04, ""];
  const speech = [a, a, syllable("pa", .07), a, a, syllable("ik", 0, .07), gap, a];
  const other = [a, a, syllable("ka", .07), a, a, syllable("ip", 0, .07), gap, a];
  const score = plan(speech, .1), count = Math.ceil(score.seconds * 100) + 1;
  const full = [...frames(other, count, .1, plan(other, .1), 4)];
  const dense = predictFoil(full);
  const rows = Array.from({ length: count }, () => new Float32Array(40).fill(-52));
  for (const mode of Object.values(place)) {
    let kept;
    const sparse = distinguish(speech, score, rows, mode, inputs => {
      kept = inputs;
      return predictFoil(inputs);
    });
    const expected = distinguish(speech, score, rows, mode, () => dense);
    assert.deepEqual(sparse, expected);
    const targets = expected.flatMap((r, i) => r === rows[i] ? [] : [i]);
    assert.ok(targets.length > 0);
    for (const [i, x] of full.entries()) {
      const needed = targets.some(j => Math.abs(i - j) <= 16 &&
        full.slice(Math.min(i, j), Math.max(i, j) + 1).every(Boolean));
      assert.deepEqual(kept[i], needed ? x : null, "frame " + i);
    }
  }
});

test("skip the foil when a stop has no eligible vowel edge", () => {
  const cluster = [syllable("pɹaʊd", .08, .06)];
  assert.equal(distinguish(cluster, plan(cluster), rows, place.pc0, assert.fail), rows);
});
