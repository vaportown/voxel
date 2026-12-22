import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { Singer, render, rate } from "../singer.mjs";
import { features } from "../envelope.mjs";
import { plan, syllable } from "../plan.mjs";
import { harmonics } from "../tools/harmonics.mjs";

const line = [
  [60, 0.45, "laɪt"],
  [65, 0.5, "-"],
  [null, 0.25, ""],
  [60, 0.3, "hoʊm"],
];
const envelope = {
  version: 1,
  weights: { bias: Array.from({ length: 20 }, (_, i) => (i < 4 ? -5 : 4)) },
};

test("the held-out words, IPA, and teacher pronunciations are disjoint", () => {
  const rows = JSON.parse(
    readFileSync(new URL("../training/corpus.json", import.meta.url)),
  );
  for (const row of rows) {
    assert.ok(["train", "test"].includes(row.split));
    row.words.forEach((w) => syllable(w.ipa));
  }
  for (const key of ["word", "ipa", "phones"]) {
    const labels = (split) =>
      new Set(
        rows
          .filter((r) => r.split === split)
          .flatMap((r) => r.words.map((w) => w[key])),
      );
    const test = labels("test"),
      train = labels("train");
    assert.ok(train.size && test.size);
    for (const label of test) assert.ok(!train.has(label));
  }
});

test("the feature vector follows a tie and bounds pitch extrapolation", () => {
  const { notes } = plan(line);
  const first = features(notes[0].group, 60),
    hold = features(notes[1].group, 65);
  assert.deepEqual({ ...first, pitch: hold.pitch }, hold);
  assert.equal(first["v:aɪ"], 1);
  assert.equal(features(notes[0].group, 84).pitch, 1);
  assert.equal(features(notes[0].group, 36).pitch, -1);
});

test("the dry setting is bit exact, and the wet setting changes timbre without moving notes", () => {
  const dry = render(line),
    wet = render(line, { envelope });
  assert.deepEqual(render(line, { envelope, detail: 0 }), dry);
  assert.equal(wet.length, dry.length);
  assert.ok(wet.some((x, i) => Math.abs(x - dry[i]) > 0.01));
  for (const [t, f] of [
    [0.43, 261.63],
    [0.76, 349.23],
  ]) {
    const measure = (y) =>
      harmonics(y.slice(Math.round(t * rate), Math.round(t * rate) + 2400), f)
        .pitch;
    assert.ok(Math.abs(measure(wet) / measure(dry) - 1) < 0.005);
  }
  const singer = new Singer(line, { envelope });
  const block = new Float32Array(131);
  for (let i = 0; i < wet.length; i += block.length) {
    const n = singer.read(block);
    assert.deepEqual(block.slice(0, n), wet.slice(i, i + n));
  }
});
test("reject malformed weights and invalid filter amounts", () => {
  for (const model of [
    {},
    { version: 1, weights: {} },
    { version: 1, weights: { bias: [1] } },
    { version: 1, weights: { bias: Array(20).fill(Infinity) } },
    { version: 1, weights: { bias: Array(20) } },
  ])
    assert.throws(() => new Singer(line, { envelope: model }), /weights/);
  assert.throws(() => new Singer(line, { envelope, detail: 2 }), /detail/);
});
test("the bundled model follows live control changes between blocks", () => {
  const singer = new Singer(line);
  const prefix = new Float32Array(217);
  singer.read(prefix);
  singer.set({ detail: 1 });
  const out = new Float32Array(singer.frames - prefix.length);
  singer.read(out);
  assert.ok(out.every(Number.isFinite));
  const dry = render(line);
  assert.ok(out.some((x, i) => Math.abs(x - dry[i + prefix.length]) > 0.01));
  assert.deepEqual(render(line, { detail: 0 }), dry);
});
