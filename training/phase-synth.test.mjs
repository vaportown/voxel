import assert from "node:assert/strict";
import test from "node:test";
import { Singer, rate } from "../singer.mjs";
import { excitation } from "../quality.mjs";
import { synth, synths } from "./phase-synth.mjs";

function take(row, settings, { seed = 1, onset = 0, effort = 0.56, pitch = 57 } = {}) {
  const gesture = { pitch: [pitch, pitch, pitch], onset, coda: 0, gain: 1 };
  const singer = new Singer([[pitch, 0.155, onset ? "sɑ" : "ɑ", gesture]], { seed, effort, lead: 0 });
  singer.excite = excitation(0);
  const copy = row.slice();
  const pcm = synth(singer, Array(Math.ceil(singer.frames / 240)).fill(row), settings);
  assert.deepEqual(row, copy);
  assert.equal(pcm.length, singer.frames);
  assert.ok(pcm.every((x) => Math.abs(x) < 0.971));
  return pcm;
}

function amplitude(pcm, hz) {
  let re = 0, im = 0;
  for (let n = 0; n < pcm.length; n++) {
    const w = 2 * Math.PI * hz * n / rate;
    re += pcm[n] * Math.cos(w);
    im += pcm[n] * Math.sin(w);
  }
  return 2 * Math.hypot(re, im) / pcm.length;
}

test("the same predicted spectrum follows the oscillator across an octave", () => {
  const row = new Float32Array(40).fill(-100);
  row[4] = -22;
  for (const pitch of [57, 69]) {
    const hz = pitch === 57 ? 220 : 440;
    const pcm = take(row, synths.h1, { pitch }).subarray(480, 2880);
    const fundamental = amplitude(pcm, hz);
    assert.ok(fundamental > 0.06 && fundamental < 0.115);
    assert.ok(amplitude(pcm, hz / 2) < fundamental * 0.04);
  }
});

test("frication follows its predicted band and is deterministic for a given seed", () => {
  const row = new Float32Array(40).fill(-110);
  row[32] = -32;
  const onset = 0.11;
  const a = take(row, synths.h1, { onset });
  assert.deepEqual(a, take(row, synths.h1, { onset }));
  const b = take(row, synths.h1, { onset, seed: 5 });
  let variance = 0, diff = 0, cross = 0;
  for (let i = 240; i < 2400; i++) {
    variance += a[i] ** 2;
    diff += (a[i] - a[i - 1]) ** 2;
    cross += a[i] * b[i];
  }
  assert.ok(variance > 1 && variance < 15);
  assert.ok(diff > variance * 1.4);
  assert.ok(Math.abs(cross / variance) < 0.35);
});

test("all variants preserve silence, alter timbre, and retain peak headroom", () => {
  const row = Float32Array.from({ length: 40 }, (_, i) => -14 - Math.abs(i - 10));
  const variants = Object.values(synths).map((cfg) => take(row, cfg));
  for (let j = 1; j < variants.length; j++) assert.notDeepEqual(variants[j], variants[0]);
  const silent = take(row.fill(-120), synths.h4, { effort: 1 });
  assert.ok(silent.every((x) => x === 0));
  assert.throws(() => take(row.fill(NaN), synths.h1), /finite/);
});
