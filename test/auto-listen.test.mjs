import { test } from "node:test";
import assert from "node:assert/strict";
import {
  choose,
  design,
  evaluate,
  features,
} from "../training/auto-listen.mjs";
import { syllable } from "../plan.mjs";
import { rate } from "../singer.mjs";

test("seeded probes balance both sides and omit the fixed audit cases", () => {
  const probes = design(1729);
  assert.deepEqual(probes, design(1729));
  assert.notDeepEqual(probes, design(42));
  assert.equal(probes.length, 8);
  assert.equal(new Set(probes.map((p) => p.ipa)).size, 8);
  const fixed = { breath: 0.92, effort: 0.96, scale: 0.88, roughness: 0.9 };
  for (const { ipa, changes } of probes) {
    assert.notEqual(ipa, "ɑ");
    assert.equal(syllable(ipa).nucleus, ipa);
    for (const key of Object.keys(fixed))
      assert.notEqual(changes[key], fixed[key]);
  }
  for (const key of Object.keys(fixed))
    assert.equal(probes.filter((p) => p.side[key] === "A").length, 4);
  for (const seed of [-1, 2 ** 32, 1.5, NaN]) assert.throws(() => design(seed));
});

test("periodicity, alternating cycles, and spectral balance respond to known tones", () => {
  const tone = (frequency, gain = 1) =>
    features(
      Float32Array.from(
        { length: rate / 5 },
        (_, i) => gain * Math.sin((2 * Math.PI * frequency * i) / rate),
      ),
    );
  const steady = tone(600);
  assert.equal(
    choose("breath", steady.correlation2T, tone(650).correlation2T),
    "B",
  );
  assert.equal(
    choose("roughness", tone(500).alternateCycles, steady.alternateCycles),
    "A",
  );
  assert.equal(
    choose("effort", steady.trebleToBassDb, tone(2800).trebleToBassDb),
    "B",
  );
  assert.equal(choose("scale", steady.centroidHz, tone(2800).centroidHz), "A");
  assert.equal(
    choose("scale", steady.centroidHz, tone(600, 0.1).centroidHz),
    "tie",
  );
  assert.equal(choose("scale", 1000, 1005), "tie");
  assert.throws(() => features(new Float32Array(rate / 5)), /energy/);
  assert.throws(() => choose("scale", NaN, 0));
});

test("score reversed, tied, and repeated measurements separately", () => {
  let reads = 0;
  const mock = (mode, probe, change) => {
    assert.equal(mode, "source");
    assert.ok(Object.keys(change).length <= 1);
    reads++;
    return {
      correlation2T: change.breath ? 0.75 : 1,
      alternateCycles: change.roughness ? 0.5 : 0,
      trebleToBassDb: change.effort ? -2 : 0,
      centroidHz: change.scale ? 999 : 1000,
    };
  };
  const scores = evaluate("source", design(7), mock);
  assert.equal(reads, 8 * 6);
  assert.equal(scores.breath.wins, 8);
  assert.equal(scores.breath.meanChange, -0.25);
  assert.equal(scores.roughness.wins, 8);
  assert.equal(scores.effort.misses, 8);
  assert.equal(scores.scale.ties, 8);
  for (const score of Object.values(scores))
    assert.deepEqual(score.same, { ties: 8, nonTies: 0 });
});
