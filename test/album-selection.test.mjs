import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { fromAlbum } from "../album.mjs";
import { fromAlbum as column } from "../score.mjs";

const phrases = [
  {
    start: 0,
    entries: [null, 1, null, 0],
    notes: [[.25, .25, 60, 61, 62, 63, "a"]],
  },
  {
    start: 1,
    entries: [0, null, 1, null],
    notes: [[1.125, .125, 60, 61, 62, 63, "ə"]],
  },
];

test("each numbered part has the same entries, pickup, and end as the group", () => {
  for (const duration of [undefined, 2]) {
    const album = { phrases, duration };
    const before = structuredClone(album);
    for (const { part, line } of fromAlbum(album)) {
      const selected = fromAlbum(album, part);
      assert.deepEqual(selected, line);
      assert.equal(selected.filter(([pitch]) => pitch !== null).length, 1);
      const end = selected.reduce((time, row) => time + row[1], 0);
      assert.equal(end, duration ?? 1.5);
    }
    assert.deepEqual(album, before);
  }
});

test("ordinary parts and identity references keep the written column", () => {
  for (const identity of [false, true]) {
    const album = {
      phrases: phrases.map(({ start, notes }, i) =>
        identity ? { start, notes, entries: Array(4).fill(i) } : { start, notes },
      ),
    };
    for (const { part, line } of fromAlbum(album)) {
      assert.deepEqual(fromAlbum(album, part), line);
      assert.deepEqual(line, column(album, part));
    }
  }
});

test("numeric selection checks round entries, syllables, and part numbers", () => {
  for (const entries of [[0], [0, 0, 1, 0], [0, 0, null, 0], [0, 0, "0", 0]]) {
    const album = { phrases: [{ ...phrases[0], entries }] };
    assert.throws(() => fromAlbum(album, 2), /round|sung phrase/);
  }
  const invalid = structuredClone({ phrases });
  invalid.phrases[1].notes[0][6] = "bad?";
  assert.throws(() => fromAlbum(invalid, 2), /IPA syllable/);
  for (const part of [-1, .5, 4, NaN, Infinity])
    assert.throws(() => fromAlbum({ phrases }, part), /Choose a part/);
});

test("sing validates --part and round entries before reading a note", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "voxel-selection-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const cli = fileURLToPath(new URL("../sing.mjs", import.meta.url));
  // The invalid note keeps even a raw column reader from reaching playback.
  const album = { phrases: [{ entries: [0], notes: [null] }] };
  writeFileSync(join(dir, "input.json"), JSON.stringify(album));
  function error(...args) {
    const result = spawnSync(process.execPath, [cli, "--album", "input.json", ...args], {
      cwd: dir,
      encoding: "utf8",
      timeout: 5000,
    });
    assert.ifError(result.error);
    assert.equal(result.status, 1, result.stderr);
    return result.stderr;
  }
  for (const part of ["", " ", "01", "4"])
    assert.match(error("--part", part), /Choose a part/);
  assert.match(error(), /four entries/);
  assert.match(error("--part", "2"), /four entries/);
});
