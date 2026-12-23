import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { nuclei } from "./lab-song.mjs";
import { grid as earlier } from "./phase-song.mjs";
import { grid, resynthesize } from "./shape-song.mjs";

test("all twelve lyrics use new triples on four measurable scores", () => {
  const triples = s => {
    const words = s.toLowerCase().match(/[a-z']+/g) ?? [];
    return words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
  };
  const seen = new Set();
  function collect(value) {
    if (typeof value === "string") {
      for (const triple of triples(value)) seen.add(triple);
    } else if (Array.isArray(value?.words)) collect(value.words.map(w => w.word).join(" "));
    else if (value && typeof value === "object") Object.values(value).forEach(collect);
  }
  for (const file of ["challenge", "confirm", "generalization", "conversation", "extended",
    "unseen", "novel", "coda-lines", "contact-lines", "heldout", "phrases", "search-lines",
    "lab-lines", "lab-lyrics", "phase-lines", "shape-lines", "practice", "corpus"])
    collect(JSON.parse(readFileSync(new URL(file + ".json", import.meta.url))));
  for (const split of ["test", "thirds"]) for (const { text } of earlier(split)) collect(text);
  const cases = grid();
  assert.equal(cases.length, 48);
  for (const { text } of cases.slice(0, 12)) {
    for (const phrase of triples(text)) {
      assert.ok(!seen.has(phrase), phrase);
      seen.add(phrase);
    }
  }
  for (const { line } of cases)
    assert.ok([...nuclei(plan(line)).values()].some(g => g.notes.length));
});

test("harmonic replacement preserves power, edges and low pitches", () => {
  const input = Float32Array.from({ length: 9600 }, (_, i) =>
    .27 * Math.sin(2*Math.PI*450*i/rate) + .1 * Math.sin(2*Math.PI*225*i/rate)
    + .13 * Math.sin(2*Math.PI*150*i/rate));
  const groups = new Map([[0, { start: 0, end: .4, notes: [{ windows: [2400] }] }]]);
  const clock = hz => Float64Array.from({ length: input.length+1 }, (_, i) => i*hz/rate);
  const energy = pcm => pcm.slice(2400, 3360).reduce((sum, x) => sum+x*x, 0);
  const tone = (pcm, hz) => {
    let sum = 0;
    for (let i = 2400; i < 3360; i++) sum += pcm[i] * Math.sin(2*Math.PI*hz*i/rate);
    return Math.abs(sum/480);
  };
  assert.deepEqual(resynthesize(input, clock(175), groups, 1), input);
  const full = resynthesize(input, clock(450), groups, 1);
  const mixed = resynthesize(input, clock(450), groups, .55);
  for (const pcm of [full, mixed]) {
    assert.deepEqual(pcm.slice(0, 720), input.slice(0, 720));
    assert.deepEqual(pcm.slice(-720), input.slice(-720));
    assert.ok(Math.abs(energy(pcm) / energy(input) - 1) < 1e-6);
    assert.ok(tone(pcm, 450) > .25);
  }
  for (const hz of [150, 225]) {
    assert.ok(tone(full, hz) < .001);
    assert.ok(tone(mixed, hz) > .01 && tone(mixed, hz) < tone(input, hz));
  }
});
