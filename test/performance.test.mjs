import { test } from "node:test";
import assert from "node:assert/strict";
import { rate } from "../singer.mjs";
import { performanceScore, timing } from "../training/melody/performance.mjs";

const notes = [60, 62, 64, 65, 67, 69, 71, 72, 69, 67, 65, 64];

test("synthetic timing transfers to slower and faster beats", () => {
  for (const bpm of [90, 150]) {
    const { edited, straight, fixedMs, globalSwing } = timing(bpm);
    assert.ok(edited < Math.min(straight, fixedMs, globalSwing, 4));
  }
});

test("only offbeats move, with keys aligned to sung vowels", () => {
  for (const bpm of [90, 150]) {
    const before = performanceScore(notes, bpm, false);
    const after = performanceScore(notes, bpm, true);
    assert.equal(after.singer.frames, before.singer.frames);
    after.line.forEach(([pitch, seconds, ipa], i) => {
      assert.equal(pitch, notes[i]);
      assert.equal(ipa, before.line[i][2]);
      assert.ok(seconds > 0);
      const frame = after.frames[i];
      assert.equal(frame, Math.round(after.singer.score.notes[i].group.start * rate));
      if (i % 2) assert.ok(frame > before.frames[i]);
      else assert.equal(frame, Math.round((0.2 + i * 30 / bpm) * rate));
    });
  }
});

test("reject malformed phrases and unsupported tempos", () => {
  for (const input of [[], Array(12), ...[47, 81, 62.5, NaN].map(n => notes.with(0, n))])
    assert.throws(() => performanceScore(input, 90, true), /12 MIDI/);
  assert.throws(() => performanceScore(notes, 0, true), /BPM/);
});
