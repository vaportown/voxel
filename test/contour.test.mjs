import { test } from "node:test";
import assert from "node:assert/strict";
import {
  frames,
  predictor,
  dimensions,
  contextDimensions,
  shapeSpeech,
} from "../contour.mjs";
import { speech } from "../speech.mjs";
import { render, rate } from "../singer.mjs";
import { createVoice, renderVoice } from "../voice.mjs";
import model from "../contour-profile.mjs";

test("acoustic controls use 10 ms frames and leave a silent lead", () => {
  const line = speech("Good morning.").line;
  const data = Array.from(frames(line, 70, 0.2, undefined, model.version));
  const predict = predictor(model);
  assert.equal(data.length, 70);
  assert.ok(data.slice(0, 20).every((f) => f === null));
  assert.equal(
    data[20].length,
    model.version === 2 ? contextDimensions : dimensions,
  );
  assert.ok(data[20].every(Number.isFinite));
  assert.ok(predict(null).every((x) => x === -120));
  const bands = predict(data[20]);
  assert.ok(bands.every(Number.isFinite));
  assert.equal(bands.length, 40);
  assert.notDeepEqual(bands, predict(data[35]));
});

test("bad matrix dimensions or unsafe values fail before playback", () => {
  for (const update of [
    (m) => m.layers[0].w.pop(),
    (m) => (m.layers[1].s = NaN),
    (m) => (m.layers[1].w[0] = 0.1),
    (m) => (m.layers[2].b[0] = Infinity),
    (m) => (m.version = 8),
  ]) {
    const broken = structuredClone(model);
    update(broken);
    assert.throws(() => predictor(broken));
  }
});

test("the browser block stream matches measured whole-utterance inference", () => {
  const { line } = speech("Thank you. Hi.");
  const pcm = render(line);
  const expected = shapeSpeech(line, pcm, model);
  const stream = createVoice(line);
  assert.equal(stream.frames, expected.length);
  const block = new Float32Array(128);
  const out = new Float32Array(stream.frames);
  let read;
  while ((read = stream.read(block)) > 0)
    out.set(block.subarray(0, read), stream.position - read);
  assert.deepEqual(out, expected);
  assert.ok(out.every((x) => Math.abs(x) <= 1));
  assert.ok(out.some((x, i) => Math.abs(x - pcm[i]) > 0.02));
  assert.ok(out.slice(0, 0.15 * rate).every((x) => x === 0));
  const opening = speech("Hi").line;
  assert.deepEqual(renderVoice(opening, {}, false), render(opening));
  assert.deepEqual(
    renderVoice(opening),
    shapeSpeech(opening, render(opening), model),
  );
  const song = [[60, 0.3, "si"]];
  assert.deepEqual(renderVoice(song), render(song));
});

test("the learned filter passes live voice changes to the source", () => {
  const line = speech("Yes.").line;
  const s = createVoice(line, {}, true);
  const short = new Float32Array(147);
  s.read(short);
  assert.throws(() => s.set({ breath: 10 }));
  s.set({ breath: 0.36 });
  assert.equal(s.read(short), short.length);
  assert.equal(s.position, 2 * short.length);
});

test("a held pitch change keeps the original sustain and filters both consonant edges", () => {
  const line = [
    [55, 0.48, "stɹaɪk"],
    [62, 0.62, "-"],
    [null, 0.4, ""],
    [59, 0.35, "si"],
  ];
  const settings = { resonance: 0.8, vibrato: 45 };
  const dry = render(line, settings);
  const full = renderVoice(line, settings, true);
  const stream = createVoice(line, settings, true);
  assert.equal(stream.frames, dry.length);
  const out = new Float32Array(stream.frames);
  for (let i = 0; i < out.length; i += 128)
    stream.read(out.subarray(i, i + 128));
  assert.deepEqual(out, full);
  assert.ok(out.every((x) => Number.isFinite(x) && Math.abs(x) <= 1));
  const segment = (pcm, a, b) =>
    pcm.subarray(Math.round(a * rate), Math.round(b * rate));
  const differs = (a, b) =>
    segment(out, a, b).some(
      (x, i) => Math.abs(x - dry[i + Math.round(a * rate)]) > 0.01,
    );
  assert.ok(differs(0.04, 0.2));
  assert.ok(differs(1.22, 1.3));
  // The held note starts at 680 ms, in the unmodified center of the vowel.
  assert.deepEqual(segment(out, 0.5, 0.88), segment(dry, 0.5, 0.88));
  assert.ok(segment(out, 1.34, 1.51).every((x) => x === 0));
});

test("sung note features drive the worklet and preserve rest boundaries", async () => {
  const { default: song } = await import("../song-profile.mjs");
  assert.equal(song.version, 3);
  assert.throws(
    () => createVoice(speech("Yes.").line, {}, "sung"),
    /requires a song/,
  );
  const line = [
    [57, 0.25, "fɪə"],
    [62, 0.2, "-"],
    [null, 0.32, ""],
    [64, 0.44, "tʃɔɪs"],
  ];
  const stream = createVoice(line, {}, "sung");
  const pcm = new Float32Array(stream.frames);
  for (let i = 0; i < stream.frames; i += 128)
    stream.read(pcm.subarray(i, i + 128));
  assert.deepEqual(pcm, shapeSpeech(line, render(line), song));
  assert.ok(pcm.slice(0.7 * rate, 0.75 * rate).every((x) => x === 0));
  assert.ok(pcm.every((x) => Math.abs(x) <= 1));
});
