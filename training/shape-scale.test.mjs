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

test("preserve the neutral waveform and follow a scale curve during a vowel", () => {
  function render(cfg, voice) {
    const source = new Singer([[57, 0.12, "ɛ", {
      pitch: [57, 57, 57], onset: 0, coda: 0, gain: 1,
    }]], { lead: 0, ...voice });
    source.excite = excitation(0);
    const args = [source, Array(12).fill(true), Array.from({ length: 12 }, () => row.slice())];
    return cfg ? controlled(...args, cfg) : filtered(...args, filters.f2);
  }
  const expected = render();
  for (const cfg of Object.values(controls)) {
    assert.deepEqual(render(cfg), expected);
    assert.deepEqual(render(cfg, { curves: { scale: [[0, presets.lyric.scale]] } }), expected);
    const pcm = render(cfg, { curves: { scale: [[0, presets.lyric.scale], [1, 0.88]] } });
    assert.notDeepEqual(pcm, expected);
    assert.ok(pcm.every(v => Math.abs(v) <= 1));
  }
});
