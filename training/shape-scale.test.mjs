import assert from "node:assert/strict";
import test from "node:test";
import { Singer, presets } from "../singer.mjs";
import { excitation } from "../quality.mjs";
import { vowel } from "../plan.mjs";
import { filtered, filters } from "./phase-filter.mjs";
import { power } from "./phase-blend.mjs";
import { controls, controlled, warp } from "./shape-scale.mjs";

const row = Float32Array.from({ length: 40 }, (_, j) =>
  Math.max(-75, -30 - 7 * Math.abs(j - 12), -34 - 6 * Math.abs(j - 20)));

test("both synthetic resonances move with tract scale at fixed power", () => {
  for (const cfg of Object.values(controls)) {
    assert.deepEqual(warp(row, 175, vowel.ɛ, presets.lyric.scale, cfg), row);
    for (const scale of [0.88, 1.16]) {
      const result = warp(row, 175, vowel.ɛ, scale, cfg);
      assert.ok(Math.abs(power(result) / power(row) - 1) < 1e-5);
      for (const j of [12, 20]) {
        const region = result.slice(j - 3, j + 4);
        const peak = region.indexOf(Math.max(...region)) - 3;
        assert.ok(scale < 1 ? peak < 0 : peak > 0);
      }
    }
  }
});

function render(cfg, voice, pitch = 57) {
  const source = new Singer([[pitch, 0.12, "ɛ", {
    pitch: [pitch, pitch, pitch], onset: 0, coda: 0, gain: 1,
  }]], { lead: 0, ...voice });
  source.excite = excitation(0);
  const args = [source, Array(12).fill(true), Array.from({ length: 12 }, () => row.slice())];
  return cfg ? controlled(...args, cfg) : filtered(...args, filters.f2);
}

test("preserve the neutral waveform and follow a scale curve during a vowel", () => {
  const expected = render();
  for (const cfg of Object.values(controls)) {
    assert.deepEqual(render(cfg), expected);
    assert.deepEqual(render(cfg, { curves: { scale: [[0, presets.lyric.scale]] } }), expected);
    const pcm = render(cfg, { curves: { scale: [[0, presets.lyric.scale], [1, 0.88]] } });
    assert.notDeepEqual(pcm, expected);
    assert.ok(pcm.every(v => Math.abs(v) <= 1));
  }
});

test("register controls preserve the low warp, neutral scale, and intended roughness", () => {
  const { t0, t4, t5 } = controls;
  const voice = { scale: 0.91, vibrato: 0 };
  for (const cfg of [t4, t5]) {
    assert.deepEqual(render(cfg, voice, 55), render(t0, voice, 55));
    assert.deepEqual(render(cfg, {}, 63), render(undefined, {}, 63));
    const constant = { curves: { scale: [[0, presets.lyric.scale]] } };
    assert.deepEqual(render(cfg, constant, 63), render(undefined, {}, 63));
  }
  assert.deepEqual(render(t4, voice, 63), render(undefined, voice, 63));
  const rough = { ...voice, roughness: 1 };
  assert.deepEqual(render(t5, rough, 63), render(t0, rough, 63));
  const original = render(t0, voice, 63), aligned = render(t5, voice, 63);
  assert.deepEqual(aligned.slice(0, 360), original.slice(0, 360));
  assert.deepEqual(aligned.slice(-360), original.slice(-360));
  assert.ok(aligned.some((v, i) => Math.abs(v - original[i]) > 1e-6));
  assert.ok(aligned.every(v => Math.abs(v) <= 1));
});
