import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { retime } from "../retime.mjs";
import { rate, render, Singer } from "../singer.mjs";
import { speech } from "../speech.mjs";

const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-8, a + " vs " + b);
const nucleus = ([, seconds, , g]) => seconds - g.onset - g.coda;
const frames = (line, lead) => Math.round(plan(line, lead).seconds * rate);

test("retiming preserves pauses, tail, consonants and pitch in a fresh line", () => {
  const { line } = speech("Hello, world. Are you coming home?", {
    delivery: "full",
  });
  line.push([null, 0.125, ""]);
  const original = structuredClone(line);
  const total = plan(line).seconds;
  assert.deepEqual(retime(line, total), line);
  for (const seconds of [total - 0.2, total + 0.73125]) {
    const fitted = retime(line, seconds);
    assert.equal(frames(fitted), Math.round(seconds * rate));
    for (const [i, [pitch, , ipa, g]] of line.entries()) {
      const row = fitted[i];
      assert.notEqual(row, line[i]);
      if (!g) {
        assert.deepEqual(row, line[i]);
        continue;
      }
      assert.equal(row[0], pitch);
      assert.equal(row[2], ipa);
      assert.notEqual(row[3], g);
      assert.notEqual(row[3].pitch, g.pitch);
      assert.deepEqual(row[3], g);
      assert.ok(nucleus(row) >= Math.min(0.04, nucleus(line[i])) - 1e-9);
    }
  }
  assert.deepEqual(line, original);
});

test("sparse weights change vowel ratios and skip rests when indexing", () => {
  const { line } = speech("Hi, home again.");
  const weights = { 1: 2, 2: 0 };
  const total = plan(line).seconds + 0.5;
  const fitted = retime(line, total, { weights });
  assert.equal(frames(fitted), Math.round(total * rate));
  assert.deepEqual(fitted[1], line[1]);
  assert.deepEqual(fitted[3], line[3]);
  const ratio = (i) => nucleus(fitted[i]) / nucleus(line[i]);
  close(ratio(2), ratio(0) * 2);
  close(ratio(4), ratio(0));
});

test("target seconds round once, including on both sides of a half frame", () => {
  const { line } = speech("Are you coming home?");
  for (const seconds of [1.6, 2.4, 3.05]) {
    const count = Math.round(seconds * rate);
    for (const fraction of [-0.500001, -0.5, 0, 0.499999, 0.5, 0.500001]) {
      const target = (count + fraction) / rate;
      for (const weights of [{}, { 1: 1.5, 3: 0 }]) {
        const out = retime(line, target, { weights });
        assert.equal(frames(out), Math.round(target * rate));
      }
    }
  }
});

test("reported bounds are short and can be passed back as target seconds", () => {
  const { line } = speech("/ɑ/.");
  assert.throws(() => retime(line, 0.1), /between 0\.24 and 12\.2 seconds/);
  const lead = 1 / rate;
  assert.throws(
    () => retime(line, 14, { lead }),
    /between 0\.04004 and 12\.00004 seconds/,
  );
  for (const bound of [0.04004, 12.00004])
    assert.equal(
      frames(retime(line, bound, { lead }), lead),
      Math.round(bound * rate),
    );
  line[0][1] = 2401 / rate;
  const locked = { weights: { 0: 0 } };
  assert.throws(
    () => retime(line, 0.3, locked),
    /0\.30004 seconds .*7201 frames/,
  );
  assert.deepEqual(retime(line, 0.30004, locked), line);
});

test("clamped vowels redistribute the remainder and impossible totals fail", () => {
  const { line } = speech("/ɑ/ /ɑ/.");
  const weights = { 1: 1000 };
  const small = retime(line, 0.35, { weights });
  close(small[0][1], 0.04);
  close(small[1][1], 0.11);
  const large = retime(line, 13.2, { weights });
  close(large[0][1], 1);
  close(large[1][1], 12);
  assert.throws(() => retime(line, 0.27), RangeError);
  assert.throws(() => retime(line, 24.3), RangeError);
  const locked = { weights: { 0: 0, 1: 0 } };
  assert.deepEqual(retime(line, plan(line).seconds, locked), line);
  assert.throws(() => retime(line, 1, locked), RangeError);
  line[0][1] = 0.03;
  close(retime(line, 0.27)[0][1], 0.03);
  const long = Array(51).fill(line[1]);
  assert.throws(() => retime(long, 600.3), RangeError);
  assert.equal(frames(retime(long, 600.2)), Math.round(600.2 * rate));
});

test("reject invalid targets, weights, and sung lines", () => {
  const { line } = speech("Hi.");
  for (const seconds of [NaN, Infinity, -1, 0, "0.5"])
    assert.throws(() => retime(line, seconds), /Target/);
  for (const weights of [
    null,
    [1],
    "2",
    { 1: 1 },
    { "-1": 2 },
    { "00": 1 },
    { 0: -1 },
    { 0: "1" },
    { 0: NaN },
    { 0: Infinity },
  ])
    assert.throws(() => retime(line, 0.5, { weights }), /weights|index/);
  assert.throws(() => retime([[60, 0.2, "ɑ"]], 1), /speech/);
});

test("render and streaming agree to the sample with a custom lead", () => {
  const lead = 0.005;
  const line = retime(speech("/i/.").line, 1411 / rate, { lead });
  const pcm = render(line, { lead });
  assert.equal(pcm.length, 1411);
  const stream = new Singer(line, { lead });
  const got = new Float32Array(stream.frames);
  for (let i = 0; i < got.length; i += 73) stream.read(got.subarray(i, i + 73));
  assert.deepEqual(got, pcm);
});

test("retime validates hidden weights and only reads each weight once", () => {
  const { line } = speech("Hi.");
  const weights = Object.defineProperty({}, "0", { value: -1 });
  assert.throws(() => retime(line, 0.5, { weights }), /weights/);
  let reads = 0;
  const once = {
    get 0() {
      return ++reads === 1 ? 2 : NaN;
    },
  };
  assert.equal(frames(retime(line, 0.5, { weights: once })), 12000);
  assert.equal(reads, 1);
});
