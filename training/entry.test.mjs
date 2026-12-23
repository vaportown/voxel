import assert from "node:assert/strict";
import test from "node:test";
import { entryTakes } from "./entry.mjs";
import { grid } from "./lyric.mjs";
import { renderLyric } from "./lyric-replay.mjs";

test("pitch windows and low control take stay identical for the entry experiment", () => {
  const rows = grid("lyric-range");
  for (const { pitch, line } of [rows[0], rows[24]]) {
    const { audio, attacks, groups } = entryTakes(line);
    assert.deepEqual(audio.fullDepth, renderLyric(line, "fullDepth"));
    assert.deepEqual(audio.fullEntry, renderLyric(line, "fullEntry"));
    const locked = entryTakes(line, "entry-confirm");
    assert.deepEqual(locked.audio, { fullDepth: audio.fullDepth, fullEntry: audio.fullEntry });
    assert.equal(attacks.length, 3);
    assert.ok(attacks.every(a => a.time > .02 && a.oscillator > 0 && a.target > 0));
    for (const pcm of [audio.sonorant, audio.gentleEntry, audio.fullEntry]) {
      assert.ok(pcm.every(v => Math.abs(v) <= 1));
      if (pitch === 53) assert.deepEqual(pcm, audio.fullDepth);
      else assert.ok(pcm.some((v, i) => v !== audio.fullDepth[i]));
      for (const { notes } of groups.values()) {
        for (const note of notes) for (const i of note.windows)
          assert.deepEqual(pcm.subarray(i, i + 960), audio.fullDepth.subarray(i, i + 960));
      }
    }
  }
});
