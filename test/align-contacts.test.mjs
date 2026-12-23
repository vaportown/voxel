import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { alignment, releaseTime, targets } from "../training/align-contacts.mjs";
import { coverage } from "../training/coverage.mjs";
import { prepare } from "../training/phones.mjs";

const read = (name) =>
  JSON.parse(readFileSync(new URL("../training/" + name + ".json", import.meta.url)));
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, a + " vs " + b);
const flat = (level) => new Float32Array(40).fill(level);
const quiet = Array(1024).fill(flat(-80));

// Two teacher frames per character, with one frame of leading silence.
// Assign half a space to each word as in training/conversation.py.
function fixture(text) {
  const row = prepare({ text });
  const score = plan(speech(text, { delivery: "classic" }).line);
  const edges = Array.from({ length: row.input.length + 1 }, (_, i) => 0.025 + 0.05 * i);
  const spans = row.segments.map(({ edges: [on, a, b, off] }) => {
    const start = edges[on] - (row.input[on - 1] === " " ? 0.025 : 0);
    const end = edges[off] + (row.input[off] === " " ? 0.025 : 0);
    return [start, on === a ? start : edges[a], b === off ? end : edges[b], end];
  });
  return [score, row, spans, edges, quiet];
}

test("all training and acoustic probe rows align every consonant and vowel", () => {
  const rows = [
    ...read("conversation").filter((r) => r.split === "train"),
    ...read("extended"),
    ...coverage(),
    ...read("unseen"),
    ...read("novel"),
  ];
  assert.equal(rows.length, 442);
  for (const { text } of rows) {
    const args = fixture(text);
    const [score, , spans] = args;
    const knots = alignment(...args);
    const consonants = score.phones.filter((p) => !(p.symbol in vowel));
    assert.equal(knots.length, consonants.length + score.notes.length + 1, text);
    const boundaries = new Map(knots);
    for (const p of consonants) assert.ok(boundaries.has(p.start), text);
    for (const [i, { group }] of score.notes.entries()) {
      close(boundaries.get(group.begin), spans[i][0]);
      close(boundaries.get(group.start), spans[i][1]);
    }
    close(knots.at(-1)[0], score.phones.at(-1).end);
    close(knots.at(-1)[1], spans.at(-1)[3]);
    const at = targets(knots, quiet);
    for (const [i, [t, y]] of knots.entries()) {
      if (i) assert.ok(t > knots[i - 1][0] && y > knots[i - 1][1], text);
      assert.equal(at(t)[0], -80);
    }
  }
});

test("an affricate token spans closure, burst, and frication on either side", () => {
  const args = fixture("/tʃaɪdʒ/.");
  const [score, row, [span]] = args;
  assert.equal(row.input, "ʧˈIʤ.");
  const knots = alignment(...args);
  const [start, a, b, end] = span;
  const [t, burstT, sh, first, second, d, burstD, zh] = score.phones;
  const y = new Map(knots);
  close(y.get(t.start), start);
  close(y.get(sh.start), (start + a) / 2);
  close(y.get(first.start), a);
  assert.ok(!y.has(second.start));
  close(y.get(d.start), b);
  close(y.get(zh.start), (b + end) / 2);
  for (const [closure, burst, air] of [[t, burstT, sh], [d, burstD, zh]]) {
    assert.ok(burst.burst);
    assert.ok(y.get(closure.start) < y.get(burst.start));
    assert.ok(y.get(burst.start) < y.get(air.start));
  }
});

test("reject missing, inconsistent, or nonmonotone alignment data", () => {
  const [score, row, spans, edges] = fixture("/plɛnt/.");
  assert.throws(() => alignment(score, row, [], edges, quiet), /Missing/);
  assert.throws(() => alignment(score, row, spans, edges.slice(1), quiet), /Missing/);
  const bad = { ...row, input: row.input.replace("p", "s") };
  assert.throws(() => alignment(score, bad, spans, edges, quiet), /consonant/);
  const reversed = edges.slice();
  reversed[1] = reversed[0];
  assert.throws(() => alignment(score, row, spans, reversed, quiet), /Nonmonotone/);
});

test("release estimation follows a local high-band jump and ignores low or distant peaks", () => {
  const frames = Array.from({ length: 20 }, () => flat(-80));
  const estimate = () => releaseTime(frames, 0, 0.1, 0.5);
  close(estimate(), 0.05);
  frames[4].fill(-20, 0, 17);
  frames[9].fill(-20);
  close(estimate(), 0.05);
  frames[7].fill(-45, 17, 37);
  close(estimate(), 0.05 + 0.8 * (0.065 - 0.05));
});

test("target interpolation follows changing warp slopes and clips to available frames", () => {
  const at = targets(
    [[0, 0], [0.2, 0.01], [0.3, 0.03]],
    [-80, -50, -40, -20].map(flat),
  );
  for (const [time, level] of [
    [-0.1, -80], [0.1, -65], [0.2, -50], [0.225, -45], [0.275, -30], [0.4, -20],
  ]) {
    const bands = at(time);
    assert.equal(bands.length, 40);
    for (const x of bands) close(x, level);
  }
});
