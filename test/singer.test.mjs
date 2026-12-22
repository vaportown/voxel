import test from "node:test";
import assert from "node:assert/strict";
import { plan, syllable, vowel } from "../plan.mjs";
import { parseScore, words } from "../score.mjs";
import { rate, render, Singer, presets } from "../singer.mjs";
import { songs } from "../examples.mjs";
import { harmonics } from "../tools/harmonics.mjs";
import { wav } from "../wav.mjs";

const line = parseScore(songs["Light / home"]);
const rms = (x) => Math.sqrt(x.reduce((p, v) => p + v * v, 0) / x.length);
test("vowel on beat, coda once after the hold, onset in the gap", () => {
  const { phones } = plan(line);
  assert.deepEqual(
    phones.map((p) => p.symbol),
    ["l", "a", "ɪ", "t", "t", "h", "o", "ʊ", "m"],
  );
  assert.equal(phones[1].start, 0.2);
  assert.ok(phones[1].end > 1.3);
  assert.equal(phones.filter((p) => p.burst).length, 1);
  assert.ok(phones[5].start > 2.2);
});
test("sustain pitch through the tie and leave silence in the rest", () => {
  for (const shift of [0, 12]) {
    const pcm = render(
      line.map(([m, d, s]) => [m === null ? null : m + shift, d, s]),
      { vibrato: 0 },
    );
    const frame = (t, d = 0.1) =>
      pcm.slice(Math.round((t + 0.2) * rate), Math.round((t + 0.2 + d) * rate));
    for (const [t, f] of [
      [0.28, 261.63],
      [0.82, 349.23],
      [2.46, 261.63],
    ]) {
      const expected = f * 2 ** (shift / 12);
      const { pitch } = harmonics(frame(t), expected);
      assert.ok(Math.abs(pitch / expected - 1) < 0.01);
      // Autocorrelation guards against a weak partial near the target.
      const x = frame(t),
        lag = Math.round(rate / expected);
      const corr = x.subarray(lag).reduce((s, v, i) => s + v * x[i], 0);
      assert.ok(corr / x.reduce((s, v) => s + v * v, 0) > 0.75);
    }
    for (let t = 0.42; t < 0.68; t += 0.025)
      assert.ok(rms(frame(t, 0.025)) > 0.045);
    assert.ok(rms(frame(1.6, 0.26)) < 1e-6);
  }
});
test("block boundaries, restarting and control changes", () => {
  const opts = { seed: 73 };
  const singer = new Singer(line, opts),
    offline = render(line, opts);
  const block = new Float32Array(127);
  for (let i = 0; i < offline.length; i += block.length) {
    const n = singer.read(block);
    assert.deepEqual(block.slice(0, n), offline.slice(i, i + n));
  }
  assert.equal(singer.read(block), 0);
  assert.ok(block.every((x) => x === 0));
  const live = new Singer(line, opts);
  live.read(block);
  live.set(presets.hush);
  assert.throws(() => live.set({ vibrato: 34, scale: NaN }));
  assert.equal(live.voice.vibrato, presets.hush.vibrato);
  const tail = new Float32Array(offline.length - block.length);
  live.read(tail);
  assert.ok(tail.every(Number.isFinite));
  assert.ok(tail.some((x, i) => x !== offline[i + block.length]));
  assert.deepEqual(new Singer(line, opts).position, 0);
});
test("pitch and tract limits keep vowels finite, audible and bounded", () => {
  for (const pitch of [36, 84])
    for (const scale of [0.8, 1.16]) {
      const pcm = render(
        Object.keys(vowel).map((v) => [pitch, 0.15, v]),
        { lead: 0, scale },
      );
      assert.ok(pcm.every((x) => Number.isFinite(x) && Math.abs(x) <= 1));
      for (let i = 0; i < pcm.length; i += 3600)
        assert.ok(rms(pcm.subarray(i, i + 3600)) > 0.025);
    }
});
test("the upper partials change with the vowel at constant pitch", () => {
  const measure = (v) =>
    harmonics(
      render([[60, 0.7, v]], { vibrato: 0 }).slice(14400, 16800),
      261.63,
    ).db;
  const ah = measure("ɑ"),
    oo = measure("u");
  assert.ok(ah[3] > oo[3] + 10);
});
test("the lexicon, examples, short clusters and bad input", () => {
  for (const word of Object.values(words)) syllable(word);
  for (const song of Object.values(songs)) plan(parseScore(song));
  const { phones } = plan(
    [
      [72, 0.04, "stɹɛŋθs"],
      [70, 0.04, "spɹɪŋ"],
    ],
    0,
  );
  for (const [i, p] of phones.entries()) {
    assert.ok(p.start >= 0 && p.end > p.start);
    if (i) assert.ok(phones[i - 1].end <= p.start + 1e-10);
  }
  for (const bad of [
    [],
    [[60, 1, "-"]],
    [[60, 1, "abc!"]],
    [[60, 1, "aɑ"]],
    [[60, Infinity, "i"]],
    [[null, 601, ""], ...line],
  ])
    assert.throws(() => plan(bad));
  assert.throws(() => new Singer(line, { timbre: 1 }));
  assert.throws(() => new Singer(line, { seed: NaN }));
});
test("WAV header and frame count", () => {
  const pcm = render(line);
  const bytes = wav(pcm),
    view = new DataView(bytes.buffer);
  assert.equal(view.getUint32(24, true), rate);
  assert.equal(view.getUint32(40, true), 2 * pcm.length);
  assert.equal(pcm.length, Math.round(3.82 * rate));
  assert.throws(() => wav([NaN]));
});
test("a zero-time entrance keeps the consonant without moving the next note", () => {
  const { phones, notes, seconds } = plan(
    [
      [60, 0.3, "saɪ"],
      [62, 0.4, "li"],
    ],
    0,
  );
  assert.equal(phones[0].symbol, "s");
  assert.equal(phones[0].start, 0);
  assert.ok(phones[0].end > 0.05);
  assert.equal(notes[1].start, 0.3);
  assert.equal(seconds, 0.7);
  const fast = plan(
    [
      [60, 0.04, "stɹɛŋθs"],
      [63, 0.05, "kɑm"],
    ],
    0,
  );
  assert.equal(fast.phones[0].symbol, "s");
  assert.ok(fast.phones.find((p) => p.symbol === "ɛ").end < 0.04);
});
