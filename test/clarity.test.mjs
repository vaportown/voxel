import assert from "node:assert/strict";
import test from "node:test";
import { enhancer } from "../clarity.mjs";
import { createVoice, renderVoice } from "../voice.mjs";
import { speech } from "../speech.mjs";

const flat = (db) => new Float32Array(40).fill(db);

test("bypass preserves identity and spectral contrast leaves the input intact", () => {
  const input = flat(-45);
  const sharpen = enhancer(1, 0);
  assert.equal(enhancer(0, 0)(input), input);
  assert.deepEqual(sharpen(input), input);
  input[12] = -37;
  const out = sharpen(input);
  assert.ok(out[12] > -37 && out[11] < -45);
  assert.equal(out[8], -45);
  assert.equal(input[12], -37);
  assert.equal(input[11], -45);
});

test("onsets decay to a steady level and silence resets only that stream", () => {
  const a = enhancer(0, 1);
  const b = enhancer(0, 1);
  const quiet = flat(-53);
  const loud = flat(-45);
  assert.deepEqual(a(quiet), quiet);
  const onset = a(loud);
  assert.ok(onset[0] > -45);
  assert.ok(a(loud)[0] < onset[0]);
  assert.deepEqual(b(loud), loud);
  assert.deepEqual(a(flat(-120)), flat(-120));
  assert.deepEqual(a(quiet), quiet);
  assert.ok(b(quiet)[0] < -53);
  assert.deepEqual(b(flat(-90)), flat(-90));
  assert.deepEqual(b(loud), loud);
});

test("combined corrections respect the dB bounds, loud bands, and quiet bands", () => {
  const boost = enhancer(1, 1);
  boost(flat(-65));
  const input = flat(-60);
  input.set([-2, -108, -19, -95, -26, -120, 0]);
  const out = boost(input);
  for (let i = 0; i < input.length; i++)
    assert.ok(Math.abs(out[i] - input[i]) <= 5);
  assert.deepEqual([...out.slice(0, 7)], [-2, -108, -18, -95, -21, -120, 0]);
  for (const bad of [-0.1, 1.01, NaN, "1"]) {
    assert.throws(() => enhancer(bad, 0));
    assert.throws(() => enhancer(0, bad));
  }
  assert.throws(() => boost(flat(NaN)));
  assert.throws(() => boost(new Float32Array(39)));
});

test("all three contrast filters are continuous across block sizes and isolated by stream", () => {
  const { line } = speech("A test.");
  const raw = renderVoice(line);
  const outputs = [];
  for (const name of ["formants", "attacks", "combined"]) {
    const expected = renderVoice(line, {}, name);
    assert.ok(expected.some((x, i) => x !== raw[i]));
    assert.ok(expected.every((x) => Number.isFinite(x) && Math.abs(x) <= 1));
    const stream = createVoice(line, {}, name);
    assert.equal(stream.frames, raw.length);
    const got = new Float32Array(stream.frames);
    for (let start = 0; start < got.length; start += 137)
      stream.read(got.subarray(start, start + 137));
    assert.deepEqual(got, expected);
    for (const other of outputs) assert.ok(got.some((x, i) => x !== other[i]));
    outputs.push(got);
  }

  assert.throws(() => createVoice([[60, 0.4, "ɑ"]], {}, "combined"), /spoken/);
});
