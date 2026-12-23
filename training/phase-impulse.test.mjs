import assert from "node:assert/strict";
import test from "node:test";
import { frames } from "../contour.mjs";
import { Singer } from "../singer.mjs";
import { carriers, project } from "./phase-oracle.mjs";
import { impulse, impulses } from "./phase-impulse.mjs";

function render(cfg, { onset = 0, ipa = "ɑ", low = -24, ...voice } = {}) {
  const line = [[57, 0.137, ipa, { pitch: [57, 57, 57], gain: 1, onset, coda: 0 }]];
  const source = new Singer(line, { lead: 0, ...voice });
  const seed = source.rng;
  const inputs = [...frames(line, Math.ceil(source.frames / 240), 0, source.score, 4)];
  const row = Float32Array.from({ length: 40 }, (_, j) =>
    Math.max(-75, low - 10 * Math.abs(j - 4), -40 - 4 * Math.abs(j - 22)));
  const rows = inputs.map(() => row);
  const copy = row.slice();
  const pcm = impulse(source, inputs, rows, cfg);
  assert.deepEqual(row, copy);
  assert.equal(pcm.length, source.frames);
  assert.ok(pcm.every(v => Math.abs(v) <= 1));
  return { pcm, seed, rows };
}

test("a constant programmed pitch reproduces the fractional impulse diagnostic", () => {
  const { pcm, seed, rows } = render(impulses.i0);
  const hz = Array(Math.ceil(pcm.length / 120)).fill(220);
  const reference = carriers(pcm.length, { start: 0, step: 0.005, hz }, seed);
  const target = project(reference.pulse, rows);
  assert.ok(pcm.every((v, i) => Math.abs(v - target[i]) < 1e-6));
  assert.ok(pcm.some(v => Math.abs(v) > 0.01));
});

test("phone and energy gates distinguish voiced and unvoiced intervals", () => {
  const { i0, i1, i2 } = impulses;
  const weak = { ipa: "zɑ", onset: 0.07, low: -61 };
  const strong = { ...weak, low: -23 };
  assert.notDeepEqual(render(i0, weak).pcm, render(i2, weak).pcm);
  assert.deepEqual(render(i0, strong).pcm, render(i2, strong).pcm);
  assert.notDeepEqual(render(i1, strong).pcm, render(i2, strong).pcm);
  assert.deepEqual(render(i0, { ipa: "sɑ", onset: 0.07 }).pcm,
    render(i1, { ipa: "sɑ", onset: 0.07 }).pcm);
});

test("controls retain deterministic variation after band redistribution", () => {
  const opts = { effort: 0.7, breath: 0.4, roughness: 0.75 };
  for (const cfg of [impulses.i3, impulses.i4, impulses.i5]) {
    const { pcm } = render(cfg, opts);
    assert.deepEqual(render(cfg, opts).pcm, pcm);
    for (const alt of [{ seed: 8 }, { breath: 0 }, { roughness: 0 }])
      assert.notDeepEqual(render(cfg, { ...opts, ...alt }).pcm, pcm);
  }
});
