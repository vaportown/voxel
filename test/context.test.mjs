import { test } from "node:test";
import assert from "node:assert/strict";
import {
  contextDimensions,
  dimensions,
  frames,
  predictor,
  shapeSpeech,
} from "../contour.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";

const song = [
  [55, 0.18, "stɹaɪk"],
  [60, 0.12, "-"],
  [null, 0.2, ""],
  [59, 0.2, "hoʊm"],
];
function features(line, version) {
  const score = plan(line);
  return Array.from(
    frames(line, Math.ceil(100 * score.seconds), 0.2, score, version),
  );
}

test("context keeps the complete original prefix in speech, holds and rests", () => {
  for (const line of [
    song,
    speech("Good morning. Did you lock the garage?").line,
  ]) {
    const original = features(line, 1);
    const expanded = features(line, 2);
    for (const [i, x] of original.entries()) {
      if (!x) {
        assert.equal(expanded[i], null);
        continue;
      }
      assert.equal(expanded[i].length, contextDimensions);
      assert.ok(expanded[i].every(Number.isFinite));
      assert.deepEqual(expanded[i].subarray(0, dimensions), x);
    }
  }
});

test("burst channels distinguish stop identity and skip the matching closure", () => {
  const burst = (stop) => features([[55, 0.2, stop + "i"]], 2)[19];
  for (const [i, stop] of [..."ptkbdɡ"].entries()) {
    const x = burst(stop);
    assert.equal(x[contextDimensions - 6 + i], 2);
    // No left neighbour. The closure belongs to this same consonant.
    assert.ok(x[dimensions] > 0);
    assert.equal(x[dimensions + 39], 0);
  }
});

test("context distinguishes remote vowels but does not link across rests", () => {
  const at = (v, pause, index) =>
    features([[55, 0.3, "is"], ...pause, [55, 0.18, v]], 2)[index];
  // 100 ms before the next vowel, all five v1 offsets are identical.
  const front = at("i", [], 40),
    back = at("u", [], 40);
  assert.deepEqual(front.slice(0, dimensions), back.slice(0, dimensions));
  assert.notDeepEqual(front, back);
  const rest = [[null, 0.12, ""]];
  assert.deepEqual(at("i", rest, 49), at("u", rest, 49));
  const next = (x) => Math.max(...x.slice(dimensions + 39, dimensions + 78));
  assert.ok(next(at("i", [], 49)) > next(front));
});

test("version two validates layer sizes and drives the offline transfer", () => {
  const layer = (n, m) => ({
    w: Array(n * m).fill(1),
    b: Array(m).fill(0),
    s: 0.01,
  });
  const model = {
    version: 2,
    layers: [layer(contextDimensions, 1), layer(1, 1), layer(1, 40)],
  };
  const predict = predictor(model);
  assert.throws(() => predictor({ ...model, version: 1 }), /weights/);
  assert.throws(() => predict(new Float32Array(dimensions)), /feature count/);
  assert.throws(() => features(song, 4), /speech/);
  assert.throws(() => features(song, 5), /version/);
  const pcm = new Float32Array(600);
  const output = shapeSpeech([[55, 0.04, "ɑ"]], pcm, model, 1, 0);
  assert.equal(output.length, pcm.length);
  assert.ok(output.every(Number.isFinite));
  assert.ok(output.some((x) => x !== 0));
});
