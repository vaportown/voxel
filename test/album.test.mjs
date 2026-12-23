import assert from "node:assert/strict";
import test from "node:test";
import { fromAlbum } from "../album.mjs";
import { plan } from "../plan.mjs";
import { fromAlbum as partLine } from "../score.mjs";
import { rate, render } from "../singer.mjs";

const notes = [
  [0.25, 0.12499, 69, 64, 57, 45, "u", "oo"],
  [0.375, 0.12501, 71, 62, 55, 43, "-", ""],
  [0.5, 0.125, 72, 64, 57, 45, "ɑ", "ah"],
];
const song = { duration: 0.75, phrases: [{ start: 0.25, end: 0.625, notes }] };

test("the four album parts share an absolute clock and preserve holds and rests", () => {
  const before = structuredClone(song);
  const parts = fromAlbum(song);
  assert.deepEqual(parts.map(p => p.name), ["soprano", "alto", "tenor", "bass"]);
  for (const [i, { part, line, lead }] of parts.entries()) {
    assert.equal(part, i);
    assert.equal(lead, 0);
    assert.deepEqual(line, partLine(song, i));
    assert.deepEqual(fromAlbum(song, i), line);
    const score = plan(line, lead);
    assert.deepEqual(score.notes.map(n => [n.start, n.pitch]), notes.map(n => [n[0], n[2+i]]));
    assert.equal(score.notes[0].group, score.notes[1].group);
    const pcm = render(line, { lead });
    assert.equal(pcm.length, rate * song.duration);
    assert.ok(pcm.every(Number.isFinite));
    assert.ok(pcm.subarray(0, rate * .2).every(x => x === 0));
    assert.ok(pcm.subarray(rate * .3, rate * .45).some(x => Math.abs(x) > .01));
  }
  parts[0].line[1][0] = 60;
  assert.deepEqual(song, before);
  assert.equal(parts[1].line[1][0], 64);
});

test("rounds delay the source phrase with its pickup and share the last release", () => {
  const round = { phrases: Array.from({ length: 4 }, (_, i) => ({
    start: i + .125,
    entries: [0, 1, 2, 3].map(part => part === i ? 0 : null),
    notes: i ? [[i + .125, .25, 60, 55, 50, 45, "i", "ee"]] : notes,
  })) };
  const before = structuredClone(round);
  for (const { line, lead, part } of fromAlbum(round, { lead: .125 })) {
    const score = plan(line, lead);
    assert.equal(lead, .125);
    assert.equal(score.seconds, 3.75);
    assert.deepEqual(line[0], [null, part + .25, ""]);
    assert.deepEqual(score.notes.map(n => n.start), notes.map(n => part + lead + n[0]));
    assert.deepEqual(score.notes.map(n => n.pitch), notes.map(n => n[2 + part]));
    assert.deepEqual(score.phones.map(p => p.symbol), ["u", "ɑ"]);
  }
  assert.deepEqual(round, before);
});

test("invalid notes, timings, and round references fail before playback", () => {
  for (const x of [4, -1, 2.5, null, [], "0", { lead: -1 }, { lead: NaN }])
    assert.throws(() => fromAlbum(song, x));
  for (const entries of [[0, 0], [0, 0, 0, 1], [0, null, 0, 0], [0, 0, "0", 0]])
    assert.throws(() => fromAlbum({ phrases: [{ entries, notes }] }));
  for (const [i, value] of [[0, .3], [5, 22], [6, "i.i"], [6, "-"]]) {
    const copy = structuredClone(song);
    copy.phrases[0].notes[0][i] = value;
    assert.throws(() => fromAlbum(copy));
  }
  assert.throws(() => fromAlbum({ ...song, duration: .5 }));
});
