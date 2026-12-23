import { test } from "node:test";
import assert from "node:assert/strict";
import { contextDimensions, frames, sungDimensions } from "../contour.mjs";
import { plan } from "../plan.mjs";

function features(line, lead = 0, version = 3) {
  const score = plan(line, lead);
  const count = Math.ceil(Math.round(score.seconds * 24000) / 240);
  return Array.from(frames(line, count, lead, score, version));
}

const musical = (x) => x.slice(contextDimensions);

test("sung features preserve every v2 input and silent frame", () => {
  const line = [
    [51, 0.19, "tʃɛəndʒ"],
    [59, 0.16, "-"],
    [null, 0.32, ""],
    [68, 0.34, "stɹaɪk"],
    [70, 0.18, "fɪə"],
  ];
  assert.equal(sungDimensions, contextDimensions + 12);
  for (const lead of [0, 0.2]) {
    const original = features(line, lead, 2);
    const sung = features(line, lead);
    assert.equal(sung.length, original.length);
    for (const [i, x] of original.entries()) {
      if (x === null) {
        assert.equal(sung[i], null);
        continue;
      }
      assert.equal(sung[i].length, sungDimensions);
      assert.ok(sung[i].every(Number.isFinite));
      assert.deepEqual(sung[i].subarray(0, contextDimensions), x);
    }
  }
});

test("pitch and duration have independent inputs on a held vowel", () => {
  const at = (pitch, duration) => features([[pitch, duration, "ɑ"]])[10];
  const low = at(48, 0.25);
  const high = at(72, 0.25);
  assert.deepEqual(
    low.subarray(0, contextDimensions),
    high.subarray(0, contextDimensions),
  );
  assert.deepEqual([...musical(low).slice(-3)], [1, 0, 0]);
  assert.deepEqual([...musical(high).slice(-3)], [0, 0, 1]);
  const long = musical(at(48, 0.5));
  assert.deepEqual(long.slice(0, 2), musical(low).slice(0, 2));
  assert.deepEqual([...long.slice(2, 4)], [0.5, 0.5]);
  assert.deepEqual([...musical(low).slice(2, 4)], [0.25, 0.25]);
  assert.equal(long[4], musical(low)[4] / 2);
});

test("a glide across ties changes pitch target without restarting the vowel", () => {
  const data = features([
    [48, 0.25, "aɪ"],
    [60.5, 0.25, "-"],
    [72, 0.25, "-"],
    [55, 0.25, "i"],
  ]);
  // The singer interpolates between these targets. Note progress restarts
  // on each tie, while syllable age continues until the next attack.
  for (const [i, pitch, hold, nextHold] of [
    [0, 48, 0, 1],
    [25, 60.5, 1, 1],
    [50, 72, 1, 0],
    [75, 55, 0, 0],
  ]) {
    const x = musical(data[i]);
    assert.equal(x[0], Math.fround((pitch - 60) / 18));
    assert.equal(x[2], 0.25);
    assert.equal(x[3], hold || nextHold ? 0.75 : 0.25);
    assert.equal(x[4], 0);
    assert.equal(x[7], hold);
    assert.equal(x[8], nextHold);
    if (hold) assert.ok(x[5] >= musical(data[i - 1])[5]);
    else assert.equal(x[5], 0);
  }
});

test("a consonant pickup after a rest uses the incoming pitch and zero phase", () => {
  const data = features(
    [
      [48, 0.25, "u"],
      [null, 0.25, ""],
      [72, 0.25, "pi"],
      [null, 0.1, ""],
    ],
    0.125,
  );
  // The note starts at 625 ms and /p/ begins 76 ms earlier.
  assert.ok(data.slice(0, 13).every((x) => x === null));
  assert.ok(musical(data[37])[0] < 0);
  assert.ok(data.slice(38, 55).every((x) => x === null));
  const pickup = musical(data[55]);
  assert.equal(pickup[0], musical(data[63])[0]);
  assert.ok(pickup[0] > 0);
  assert.equal(pickup[4], 0);
  assert.ok(musical(data[63])[4] > 0);
  assert.equal(data.length, 98);
  assert.ok(data.slice(88).every((x) => x === null));
});

test("speech gestures cannot enter the singing feature path", () => {
  const speech = { pitch: [60, 61, 60], onset: 0, coda: 0, gain: 1 };
  assert.throws(() => features([[60, 0.2, "ɑ", speech]]), /singing score/);
});
