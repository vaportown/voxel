import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { frames } from "../contour.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { periodicDimensions, periodicFeatures } from "./cycle-features.mjs";
import { mapping, trainingRows } from "./cycle-fit.mjs";
import { prepare } from "./phones.mjs";

test("periodicity examples contain only the conversation training split", () => {
  const corpus = JSON.parse(readFileSync(new URL("conversation.json", import.meta.url)));
  const rows = trainingRows();
  assert.equal(rows.length, 64);
  assert.deepEqual(rows, corpus.filter(r => r.split === "train").map(prepare));
  const held = new Set(corpus.filter(r => r.split !== "train").map(r => r.text));
  assert.ok(rows.every(r => !held.has(r.text)));
});

test("a stop release retains the side phones, burst place, and edge features", () => {
  const { line } = speech("Tea.");
  const xs = [...frames(line, 40, .2, plan(line), 4)];
  assert.ok(xs.includes(null));
  const x = xs.find(row => row?.[205]);
  const saved = x.slice();
  const y = periodicFeatures(x);
  assert.equal(y.length, periodicDimensions);
  assert.ok(y.every(v => v >= 0 && v <= 1));
  assert.equal(y[39], 1); // shared burst channel
  assert.equal(y[45], 1); // release flag
  assert.equal(y[46], 0); // unvoiced
  assert.ok(y[50] > 0 && y[89 + 3] > 0); // initial rest and following /i/
  assert.equal(y[147], 1); // /t/ burst
  assert.ok(y[176] > 0); // aspirated
  assert.deepEqual(x, saved);
  assert.throws(() => periodicFeatures(null));
  assert.throws(() => periodicFeatures(x.slice(0, 312)));
  x[206] = NaN;
  assert.throws(() => periodicFeatures(x));
});

test("map active frames to teacher seconds on both sides of a consonant boundary", () => {
  const row = prepare({ text: "Me.", split: "train" });
  const { line } = speech(row.text);
  const score = plan(line);
  const [m, i] = score.phones;
  const source = [...frames(line, 60, score.lead, score, 4)];
  const spans = [[.05, .15, .36, .36]], edges = [.05, .15, .23, .36, .4];
  const pcm = new Float32Array(12000);
  const records = mapping(row, spans, edges, pcm);
  assert.equal(records.length, source.filter(Boolean).length);
  let k = 0;
  for (const [index, x] of source.entries()) {
    if (!x) continue;
    const [actual, features] = records[k++];
    const t = index * .01;
    const expected = t < i.start ? .05 + .1 * (t - m.start) / (m.end - m.start)
      : .15 + .21 * (t - i.start) / (i.end - i.start);
    assert.ok(Math.abs(actual - expected) < 1e-8);
    assert.deepEqual(features, periodicFeatures(x));
  }
  assert.throws(() => mapping(row, spans, [], pcm));
  assert.throws(() => mapping(row, spans, edges, pcm.subarray(0, 2400)));
  assert.throws(() => mapping({ ...row, tokens: [] }, spans, edges, pcm));
});
