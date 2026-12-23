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
  // Independent pre-extraction probes from b56b22b. Replay and the
  // package use the same DSP, so parity alone could miss common drift.
  const indices = [7400, 8700, 19550, 20075, 22080, 27072, 30150, 31530, 32660, 33000, 37044, 39007];
  const shared = [.03209335, -.05931246, .05682810, .11463486, .08462949,
    -.00401320, .02199764, -.06929585, -.04278337, -.01588191];
  for (const [pcm, samples, power] of [
    [full, [-.05817202, -.09152976, ...shared], .00293653423],
    [low, [-.06011605, -.09415802, ...shared], .00293819020],
  ]) {
    for (const [i, frame] of indices.entries())
      assert.ok(Math.abs(pcm[frame] - samples[i]) < 1e-5);
    assert.ok(Math.abs(pcm.reduce((s, x) => s + x * x, 0) / pcm.length - power) < 1e-7);
  }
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
