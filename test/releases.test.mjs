import assert from "node:assert/strict";
import test from "node:test";
import { balanceRelease } from "../releases.mjs";
import { carrier } from "../singing-core.mjs";
import { rate } from "../singer.mjs";

const frame = (t) => Math.round(t * rate);
const energy = (a) => a.reduce((sum, x) => sum + x * x, 0) / a.length;

test("a missing burst and fricative recover inside their own windows", () => {
  const source = carrier(
    [
      [59, 0.52, "pɛθ"],
      [null, 0.15, ""],
      [69, 0.4, "aɪs"],
    ],
    { seed: 71 },
  );
  const original = source.pcm.slice();
  const gestures = source.score.phones.filter((p) => p.noise);
  assert.deepEqual(
    gestures.map((p) => p.symbol),
    ["p", "θ", "s"],
  );
  const weak = original.slice();
  for (const p of gestures) weak.fill(0, frame(p.start), frame(p.end));
  const recovered = balanceRelease(weak.slice(), source);
  assert.deepEqual(recovered, balanceRelease(weak.slice(), source));
  assert.deepEqual(source.pcm, original);
  let last = 0;
  for (const p of gestures) {
    const begin = frame(p.start),
      end = frame(p.end);
    assert.deepEqual(
      recovered.subarray(last, begin + 1),
      weak.subarray(last, begin + 1),
    );
    assert.ok(energy(recovered.subarray(begin, end)) > 1e-8, p.symbol);
    last = end - 1;
  }
  assert.deepEqual(recovered.subarray(last), weak.subarray(last));
});

test("the nearby vowel sets release level independently of the next syllable", () => {
  const source = carrier(
    [
      [65, 0.43, "ɛθ"],
      [62, 0.5, "ɑ"],
    ],
    { seed: 53 },
  );
  const p = source.score.phones.find((p) => p.symbol === "θ");
  const start = frame(p.start),
    end = frame(p.end);
  function render(amplitude) {
    const y = source.pcm.slice();
    for (let i = 0; i < start; i++)
      y[i] = amplitude * Math.sin((2 * Math.PI * i) / 72);
    y.fill(0, start, end);
    return balanceRelease(y, source).subarray(start, end);
  }
  assert.equal(energy(render(0)), 0);
  const quiet = energy(render(0.025)),
    loud = energy(render(0.05));
  assert.ok(quiet > 0 && Math.abs(loud / quiet - 4) < 0.01);
});

test("strong sibilants soften while a silent carrier adds no noise", () => {
  const source = carrier([[66, 0.47, "soʊ"]], { seed: 13 });
  const p = source.score.phones.find((p) => p.symbol === "s");
  const start = frame(p.start),
    end = frame(p.end);
  const loud = source.pcm.slice();
  for (let i = start; i < end; i++)
    loud[i] = 0.6 * Math.sin((2 * Math.PI * i) / 4);
  const corrected = balanceRelease(loud.slice(), source);
  const ratio =
    energy(corrected.subarray(start, end)) / energy(loud.subarray(start, end));
  assert.ok(ratio > 0 && ratio < 0.9);
  assert.deepEqual(corrected.subarray(end), loud.subarray(end));
  const muted = loud.slice().fill(0, start, end);
  const empty = { ...source, pcm: new Float32Array(muted.length) };
  assert.deepEqual(balanceRelease(muted.slice(), empty), muted);
});

test("short noisy clusters stay finite and do not change rests", () => {
  const source = carrier(
    [
      [60, 0.055, "tɛksts"],
      [null, 0.2, ""],
      [66, 0.1, "n̩"],
    ],
    { lead: 0 },
  );
  const before = source.pcm.slice();
  const result = balanceRelease(before.slice(), source);
  assert.equal(result.length, before.length);
  assert.ok(result.every(Number.isFinite));
  assert.deepEqual(
    result.subarray(frame(0.055)),
    before.subarray(frame(0.055)),
  );
});
