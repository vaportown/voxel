import assert from "node:assert/strict";
import test from "node:test";
import { parseScore, renderSinging } from "../singing.mjs";
import { renderLyric } from "../training/lyric-replay.mjs";

test("both singing presets reproduce the research PCM across registers, a rest, and a tie", () => {
  const line = parseScore("@180 G3 sing R:.5 G4 me A4 home G4 -");
  const full = renderSinging(line);
  const low = renderSinging(line, {}, "lowNotch");
  assert.ok(full instanceof Float32Array);
  assert.equal(full.length, (0.2 + 1.5) * 24000);
  assert.ok(full.some(Boolean) && full.every(x => Math.abs(x) <= 1));
  assert.deepEqual(full, renderLyric(line, "fullDepth"));
  assert.deepEqual(low, renderLyric(line, "lowNotch"));
  assert.notDeepEqual(full, low);
});

test("custom voices follow the score clock with zero lead and a consonant pickup", () => {
  const line = parseScore("@150 G3 stay R:.5 E4:.5 oh");
  const voice = { lead: 0, seed: 37, vibrato: 54, glide: 0.02,
    curves: { breath: [[0, 0.2], [2, 0.7]] } };
  const pcm = renderSinging(line, voice, "fullDepth");
  assert.equal(pcm.length, 19200);
  assert.deepEqual(pcm, renderSinging(line, voice));
  assert.notDeepEqual(pcm, renderSinging(line, { ...voice, seed: 38 }));
  assert.notDeepEqual(pcm, renderSinging(line, { ...voice, vibrato: 0 }));
  assert.ok(pcm.subarray(10800, 13200).every(x => x === 0));
  assert.ok(pcm.subarray(0, 9600).some(Boolean));
  assert.ok(pcm.subarray(14400).some(Boolean));
});

test("syllabic consonants and short vowels skip sustained pitch correction", () => {
  const line = parseScore("@300 C2 /n̩/ C6:.2 /kæ/");
  const pcm = renderSinging(line, { lead: 0.05 });
  assert.equal(pcm.length, 6960);
  assert.ok(pcm.some(Boolean) && pcm.every(x => Math.abs(x) <= 1));
  assert.deepEqual(pcm, renderSinging(line, { lead: 0.05 }, "lowNotch"));
});

test("the singing runtime rejects spoken gestures and invalid settings", () => {
  const line = [[60, 0.25, "a"]];
  const gesture = { pitch: [60, 61, 60], gain: 1, onset: 0, coda: 0 };
  assert.throws(() => renderSinging([[...line[0], gesture]]), /singing score/);
  assert.throws(() => renderSinging([[60, 0.25, "-"]]), /hold/);
  for (const voice of [null, [], "lyric", { lead: -1 }, { seed: 1.5 }, { breath: 2 }, { typo: 0 }])
    assert.throws(() => renderSinging(line, voice));
  for (const preset of ["toString", "upper", "fullEntry", ["fullDepth"], null])
    assert.throws(() => renderSinging(line, {}, preset), /lowNotch or fullDepth/);
});
