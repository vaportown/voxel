import assert from "node:assert/strict";
import test from "node:test";
import { renderSpeech } from "../cpu-speech.mjs";
import { renderSinging } from "../singing.mjs";
import { speech } from "../speech.mjs";
import { createSpeechRenderer } from "../speech-engine.mjs";
import { createSingingRenderer } from "../singing-engine.mjs";
import englishSpeech from "../english-speech.mjs";
import englishSinging from "../english-singing.mjs";

const voice = { lead: 0.015, seed: 44, vibrato: 9, breath: 0.28 };

test("speech renderers keep separate prior weights and filter gains", () => {
  const { line } = speech("/ti/.");
  const model = structuredClone(englishSpeech);
  const original = createSpeechRenderer(model);
  const reference = renderSpeech(line, voice);
  const filtered = renderSpeech(line, voice, "fd1");
  assert.deepEqual(original(line, voice), reference);

  model.prior.layers[2].b[8] += 0.5;
  for (const row of model.joint) row.fill(0);
  const alternate = createSpeechRenderer(model);
  const changed = alternate(line, voice);
  assert.notDeepEqual(changed, reference);
  assert.deepEqual(alternate(line, voice, "fd1"), changed);
  assert.deepEqual(original(line, voice), reference);
  assert.deepEqual(original(line, voice, "fd1"), filtered);
});

test("singing renderers keep their song and speech spectra after pack edits", () => {
  const line = [[53, 0.3, "ɑ"], [67, 0.2, "-"]];
  const model = structuredClone(englishSinging);
  const original = createSingingRenderer(model);
  const reference = renderSinging(line, voice);
  assert.deepEqual(original(line, voice), reference);

  model.song.layers[2].b[8] += 0.5;
  model.speech.layers[2].b[12] -= 0.5;
  const alternate = createSingingRenderer(model);
  assert.notDeepEqual(alternate(line, voice), reference);
  assert.deepEqual(original(line, voice), reference);
  assert.deepEqual(original(line, voice, "lowNotch"), renderSinging(line, voice, "lowNotch"));
});

test("reject incompatible predictors, damaged packed weights and invalid speech gains", () => {
  const { song, speech } = englishSinging;
  assert.throws(() => createSingingRenderer({ song: speech, speech: song }), /version/);
  assert.throws(() => createSpeechRenderer({ ...englishSpeech, prior: song }), /version/);
  const model = structuredClone(englishSpeech);
  model.joint[0][0] = NaN;
  assert.throws(() => createSpeechRenderer(model), /gains/);
  const bytes = Buffer.from(englishSpeech.packed, "base64");
  bytes.writeFloatLE(Infinity, bytes.length - 4);
  const packed = bytes.toString("base64");
  assert.throws(() => createSpeechRenderer({ ...englishSpeech, packed }), /weight/);
  assert.throws(() => createSpeechRenderer({ ...englishSpeech, packed: packed.slice(0, -8) }));
});
