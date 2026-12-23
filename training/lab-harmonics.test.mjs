import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { protect } from "./lab-harmonics.mjs";
import { songMetrics } from "./lab-song.mjs";

test("the comb suppresses odd half-harmonics at fixed vowel power and timing", () => {
  const line = [[69, 0.5, "ka"]];
  const tone = (i, hz) => Math.sin(2 * Math.PI * i * hz / rate);
  const input = Float32Array.from({ length: Math.round(plan(line).seconds * rate) },
    (_, i) => 0.3 * tone(i, 440) + 0.18 * tone(i, 220) + 0.12 * tone(i, 660));
  const saved = input.slice();
  const out = protect(line, input);
  assert.deepEqual(input, saved);
  assert.equal(out.length, input.length);
  assert.ok(out.every((x) => Math.abs(x) <= 1));
  assert.deepEqual(out.slice(0, 0.23 * rate), input.slice(0, 0.23 * rate));
  assert.deepEqual(out.slice(-720), input.slice(-720));
  const amplitude = (hz) => {
    let sum = 0;
    for (let i = 7200; i < 12000; i++) sum += tone(i, hz) * out[i];
    return Math.abs(sum) / 2400;
  };
  assert.ok(amplitude(440) > 0.29);
  assert.ok(amplitude(220) < 0.01 && amplitude(660) < 0.01);
  assert.ok(Math.abs(songMetrics(line, out).sustainDb - songMetrics(line, input).sustainDb) < 0.001);
  assert.throws(() => protect(line, input.slice(1)), /matching/);
});
