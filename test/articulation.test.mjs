import test from "node:test";
import assert from "node:assert/strict";
import { plan } from "../plan.mjs";
import { Singer, rate, render } from "../singer.mjs";

const take = [
  [60, 0.25, "bɹaɪt"],
  [62, 0.23, "sku"],
  [65, 0.29, "ʃiz"],
];
const segment = (pcm, a, b) =>
  pcm.subarray(Math.round(a * rate), Math.round(b * rate));
const energy = (pcm) => pcm.reduce((sum, x) => sum + x * x, 0);
// For the same noise source, more high-frequency energy raises the ratio
// of first-difference power to total power.
function high(pcm) {
  return (
    pcm.subarray(1).reduce((sum, x, i) => sum + (x - pcm[i]) ** 2, 0) /
    energy(pcm)
  );
}

test("zero preserves the previous seeded consonants and vowel transitions", () => {
  const pcm = render(take, { seed: 17, articulation: 0 });
  // Samples from the previous renderer, before adding gesture controls.
  for (const [i, value] of [
    [3100, 0.05132991],
    [4830, -0.0522851],
    [8400, -0.02282226],
    [11200, 0.00556715],
    [12700, -0.11232695],
    [15900, 0.01653902],
    [17900, -0.08488511],
    [21900, 0.06252938],
  ])
    assert.ok(Math.abs(pcm[i] - value) < 1e-6);
  const vowel = [[60, 0.25, "aɪ"]];
  assert.deepEqual(render(vowel), render(vowel, { articulation: 0 }));
});

test("a front vowel raises the velar burst, and lip rounding lowers /s/", () => {
  const sound = (ipa) => render([[56, 0.2, ipa]]);
  const burst = (ipa) => high(segment(sound(ipa), 0.17, 0.18));
  const hiss = (ipa) => high(segment(sound(ipa), 0.125, 0.15));
  assert.ok(burst("ki") > burst("ku") * 1.25);
  assert.ok(hiss("si") > hiss("su") * 1.1);
});

test("rounding can reach a preceding syllable but stops at a rest", () => {
  const hiss = (ipa, rest) =>
    segment(render([[56, 0.3, "is"], ...rest, [56, 0.18, ipa]]), 0.42, 0.45);
  assert.ok(high(hiss("i", [])) > high(hiss("u", [])) * 1.04);
  const pause = [[null, 0.1, ""]];
  assert.deepEqual(hiss("i", pause), hiss("u", pause));
});

test("closure voicing fades and affricates release into frication", () => {
  const ratio = (ipa, a, b) => {
    const line = [[56, 0.2, ipa]];
    return (
      energy(segment(render(line), a, b)) /
      energy(segment(render(line, { articulation: 0 }), a, b))
    );
  };
  assert.ok(ratio("bi", 0.165, 0.183) < 0.45);
  assert.ok(ratio("tʃi", 0.056, 0.075) < 0.25);
});

test("speech retains the given gestures and releases /t/ differently after /s/", () => {
  const gesture = { pitch: [54, 55, 56], onset: 0.095, coda: 0, gain: 0.9 };
  const { notes, phones } = plan(
    [
      [55, 0.24, "sti", gesture],
      [55, 0.24, "ti", gesture],
    ],
    0,
  );
  assert.deepEqual(
    notes.map((n) => n.speech),
    [gesture, gesture],
  );
  const bursts = phones.filter((p) => p.burst);
  assert.deepEqual(
    bursts.map((p) => p.aspirated),
    [false, true],
  );
  assert.ok(Math.abs(bursts[0].end - 0.095) < 1e-10);
  assert.ok(Math.abs(bursts[1].end - 0.335) < 1e-10);
});

test("a live change leaves pitch, timing, and the noise sequence intact", () => {
  const singer = new Singer(take, { articulation: 0 });
  const dry = new Singer(take, { articulation: 0 });
  assert.equal(new Singer(take).voice.articulation, 1);
  for (const x of [-0.1, 1.1, NaN])
    assert.throws(() => singer.set({ articulation: x }));
  const a = new Float32Array(127),
    b = new Float32Array(127);
  singer.read(a);
  dry.read(b);
  assert.deepEqual(a, b);
  singer.set({ articulation: 1 });
  let changed = false;
  while (singer.position < singer.frames) {
    assert.equal(singer.read(a), dry.read(b));
    assert.ok(a.every(Number.isFinite));
    changed ||= a.some((x, i) => Math.abs(x - b[i]) > 0.01);
    assert.equal(singer.phase, dry.phase);
    assert.equal(singer.rng, dry.rng);
  }
  assert.ok(changed);
});
