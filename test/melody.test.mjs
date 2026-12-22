import { test } from "node:test";
import assert from "node:assert/strict";
import { fit, predict, network } from "../training/melody/model.mjs";

test("the same four bytes can encode pitches or intervals", () => {
  const phrase = [[60, 64, 67, 65]];
  const absolute = fit(phrase, false);
  const intervals = fit(phrase, true);
  assert.deepEqual([...absolute], [60, 64, 67, 65]);
  assert.deepEqual([...intervals], [-7, -3, 0, -2]);
  assert.equal(predict(absolute, [62, 66, 69], false), 65);
  assert.equal(predict(intervals, [62, 66, 69], true), 67);
});

test("reject incomplete cases, invalid pitches and oversized models", () => {
  assert.throws(() => fit([[60, 62, 64]], true));
  assert.throws(() => fit([[60, 62, 64, NaN]], false));
  assert.throws(() => fit([Array(260).fill(60)], false));
  assert.throws(() => predict(new Int8Array(3), [60, 61, 62], true));
});

test("a tiny classifier learns a falling third and replays it in a new key", () => {
  const net = network(true);
  assert.equal(net.weights.byteLength, 796);
  net.train(fit([[60, 64, 67, 63]], true));
  assert.equal(net.next([62, 66, 69]), 65);
  assert.throws(() => net.train(fit([[60, 62, 64, 80]], true)));
});
