import assert from "node:assert/strict";
import test from "node:test";
import { frames } from "../contour.mjs";
import { Singer } from "../singer.mjs";
import { excitation } from "../quality.mjs";
import { pulse, pulses } from "./phase-pulse.mjs";

function take(cfg, options = {}, onset = 0) {
  const f = 69 + 12 * Math.log2(200 / 440);
  const speech = { pitch: [f, f, f], gain: 1, onset, coda: 0 };
  const line = [[f, 0.185, onset ? "sɑ" : "ɑ", speech]];
  const source = new Singer(line, { lead: 0.04, ...options });
  const excite = source.excite = excitation(0);
  const inputs = [...frames(line, Math.ceil(source.frames / 240), 0.04, source.score, 4)];
  // Synthetic speech-like spectrum with peaks at F0, 800 Hz, and 2 kHz.
  const vowel = Float32Array.from({ length: 40 }, (_, j) =>
    Math.max(-74, -23 - 9 * Math.abs(j - 4), -27 - 6 * Math.abs(j - 11),
      -40 - 4 * Math.abs(j - 19), -58 - 2 * Math.abs(j - 28)));
  const rows = inputs.map((x, i) => !x ? new Float32Array(40).fill(-120)
    : i < (0.04 + onset) * 100
      ? Float32Array.from({ length: 40 }, (_, j) => -42 - Math.abs(32 - j) * 2)
      : vowel);
  const copy = vowel.slice();
  const out = pulse(source, inputs, rows, cfg);
  assert.equal(out.length, source.frames);
  assert.equal(source.excite, excite);
  assert.deepEqual(vowel, copy);
  assert.ok(out.every((v) => Math.abs(v) <= 0.981));
  assert.ok(out.subarray(0, 450).every((v) => v === 0));
  return out;
}

function corr(a, start, end, lag = 120) {
  let xy = 0, norm = 0;
  for (let j = start; j < end; j++) {
    const x = a[j], y = a[j + lag];
    xy += x * y;
    norm += x * x + y * y;
  }
  return 2 * xy / norm;
}

test("both carriers follow voiced periods and release into independent frication", () => {
  for (const cfg of [pulses.p0, pulses.p3]) {
    const pcm = take(cfg, {}, 0.07);
    assert.ok(corr(pcm, 3300, 4750) > 0.8);
    assert.ok(corr(pcm, 3300, 4750, 60) < 0.5);
    assert.ok(Math.abs(corr(pcm, 1280, 2280)) < 0.3);
  }
});

test("roughness alternates cycles and aspiration follows breath", () => {
  const pcm = take(pulses.p1);
  const rough = take(pulses.p1, { roughness: 1 });
  assert.ok(corr(rough, 1450, 4700, 240) > corr(rough, 1450, 4700) + 0.1);
  const breath = take(pulses.p1, { breath: 1 });
  assert.ok(corr(breath, 1450, 4700) < corr(pcm, 1450, 4700));
  assert.deepEqual(take(pulses.p1), pcm);
  assert.notDeepEqual(take(pulses.p1, { seed: 2 }), pcm);
});

test("each excitation has a distinct result on the same envelope", () => {
  const takes = Object.values(pulses).map((cfg) => take(cfg, { effort: 0.8 }));
  for (let i = 0; i < takes.length; i++)
    for (let j = 0; j < i; j++) assert.notDeepEqual(takes[i], takes[j]);
});
