import assert from "node:assert/strict";
import test from "node:test";
import { Singer, rate } from "../singer.mjs";

const line = (seconds) => [
  [60, seconds, "tɛksts"],
  [60, 0.27, "stɑɹt"],
];

test("releases between control updates sound only inside their planned windows", () => {
  const singer = new Singer(line(0.055));
  const muted = new Singer(line(0.055));
  const missed = muted.score.phones.filter(
    (p) => p.burst && Math.ceil(p.start * 400) / 400 >= p.end,
  );
  assert.deepEqual(missed.map((p) => p.symbol), ["k", "t", "t"]);
  for (const p of missed) p.noise[2] = 0;

  const out = new Float32Array(0.26 * rate);
  const reference = new Float32Array(out.length);
  muted.read(reference);
  for (let i = 0; i < out.length; i += 127)
    singer.read(out.subarray(i, i + 127));
  const singleBlock = new Float32Array(out.length);
  new Singer(line(0.055)).read(singleBlock);
  assert.deepEqual(out, singleBlock);

  let cursor = 0;
  for (const p of missed) {
    const first = Math.ceil(p.start * rate);
    const end = Math.ceil(p.end * rate);
    assert.deepEqual(
      out.subarray(cursor, first),
      reference.subarray(cursor, first),
    );
    assert.ok(
      out
        .subarray(first, end)
        .some((x, i) => Math.abs(x - reference[first + i]) > 0.001),
      p.symbol,
    );
    cursor = end;
  }
  assert.deepEqual(out.subarray(cursor), reference.subarray(cursor));
  assert.equal(singer.rng, muted.rng);
  assert.equal(singer.phase, muted.phase);
});

test("a release starting on a control update plays once", () => {
  const gesture = { pitch: [60, 60, 60], onset: 0.004, coda: 0, gain: 1 };
  const singer = new Singer([[60, 0.05, "ti", gesture]], {
    lead: 0.0175 - gesture.onset * 0.57,
  });
  const release = singer.score.phones.find((p) => p.burst);
  assert.equal(release.start, 420 / rate);
  assert.equal(singer.bursts.length, 0);
});

test("releases sampled by the control clock retain the original seeded sound", () => {
  const singer = new Singer(line(0.27));
  const out = new Float32Array(0.47 * rate);
  singer.read(out);
  for (const [i, expected] of [
    [4440, -0.001256077],
    [7597, 0.000449067],
    [9036, -0.001780473],
    [11188, -0.041117337],
  ])
    assert.ok(Math.abs(out[i] - expected) < 1e-6);
});
