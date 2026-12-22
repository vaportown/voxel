import assert from "node:assert/strict";
import test from "node:test";
import { fromAlbum, parseScore } from "../score.mjs";

test("carol uses one vowel across a pitch change and ends in a rest", () => {
  assert.deepEqual(
    parseScore("@76 F4:1.5 Si G4:0.5 - F4 lent D4:3 night R:1"),
    [
      [65, 90 / 76, "saɪ"],
      [67, 30 / 76, "-"],
      [65, 60 / 76, "lənt"],
      [62, 180 / 76, "naɪt"],
      [null, 60 / 76, ""],
    ],
  );
});

test("a tempo change affects following notes, holds, and rests", () => {
  assert.deepEqual(parseScore("C#4 light | @120 Db4:.5 - R\nC4:2 /hoʊm/"), [
    [61, 60 / 90, "laɪt"],
    [61, 0.25, "-"],
    [null, 0.5, ""],
    [60, 1, "hoʊm"],
  ]);
});

test("limits include both endpoints", () => {
  assert.deepEqual(parseScore("@20 C2:4 ah R:195 @300 C6:0.2 oo"), [
    [36, 12, "ɑ"],
    [null, 585, ""],
    [84, 0.04, "u"],
  ]);
});

test("reject missing syllables, dangling holds, malformed tokens, and out-of-range notes", () => {
  for (const source of [
    "",
    "@80 R",
    "C4",
    "C4 -",
    "C4 ah R D4 -",
    "C4 silent",
    "C4 //",
    "C4 /saɪ",
    "C4 constructor",
    "@10 C4 ah",
    "@300.1 C4 ah",
    "@x C4 ah",
    "B1 ah",
    "C#6 ah",
    "C4:0 oh",
    "F4:19 la",
    "@60 C4:.039 ee",
    "C4 ah R:0",
    "@60 R:601 G3 la",
    "C4:0.1.2 oh",
    "H3 ah",
  ])
    assert.throws(() => parseScore(source), Error, source);
});

const album = {
  duration: 4,
  phrases: [
    {
      notes: [
        [0.5, 0.99999, 62, 59, 55, 43, "laɪt", "Light"],
        [1.5, 0.50001, 64, 60, 57, 45, "-", ""],
        [2, 0.5, 62, 59, 55, 43, "ɪz", "is"],
      ],
    },
    { notes: [[3, 0.75, 60, 55, 52, 40, "hoʊm", "home"]] },
  ],
};

test("album times preserve every onset, the pickup, breaths, and the final rest", () => {
  assert.deepEqual(fromAlbum(album, 3), [
    [null, 0.5, ""],
    [43, 1, "laɪt"],
    [45, 0.5, "-"],
    [43, 0.5, "ɪz"],
    [null, 0.5, ""],
    [40, 0.75, "hoʊm"],
    [null, 0.25, ""],
  ]);
  assert.equal(fromAlbum(album)[1][0], 62);
  assert.equal(album.phrases[0].notes[0][1], 0.99999);
});

test("album rejects invalid parts, overlaps, and holds after silence", () => {
  for (const part of [-1, 0.5, 4]) assert.throws(() => fromAlbum(album, part));
  assert.throws(() => fromAlbum({ ...album, duration: 3 }));
  const pair = album.phrases[0].notes.slice(0, 2);
  for (const start of [-1, 0.9, 1.6, Infinity, "1.5"]) {
    const notes = structuredClone(pair);
    notes[1][0] = start;
    assert.throws(() => fromAlbum({ phrases: [{ notes }] }));
  }
  for (const notes of [[], [null], [[0, 1]], [[0, 1, 60, 55, 52, 40, ""]]])
    assert.throws(() => fromAlbum({ phrases: [{ notes }] }));
});
