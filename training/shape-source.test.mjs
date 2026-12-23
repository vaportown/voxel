import assert from "node:assert/strict";
import test from "node:test";
import { frames } from "../contour.mjs";
import { excitation } from "../quality.mjs";
import { presets, Singer } from "../singer.mjs";
import { filtered, filters } from "./phase-filter.mjs";
import { controls } from "./shape-scale.mjs";
import { sources, splitPower, synthesize, voicing } from "./shape-source.mjs";

test("the two projections receive complementary powers in every band", () => {
  const row = new Float32Array(40).fill(-32);
  for (const { crossover } of Object.values(sources)) {
    const [tone, air] = splitPower(row, 1, .24, crossover);
    assert.ok(tone[0] > air[0] && tone[39] < air[39]);
    for (let i = 0; i < 40; i++)
      assert.ok(Math.abs(10 ** ((tone[i] + 32) / 10) + 10 ** ((air[i] + 32) / 10) - 1) < 1e-5);
    assert.deepEqual(splitPower(row, 0, .24, crossover)[0], row);
  }
});

test("the voiced split retains initial frication, timing, and the seed", () => {
  const line = [[57, .18, "sɑ", { pitch: [57, 58, 57], gain: 1, onset: .07, coda: 0 }]];
  const render = (cfg, seed = 1) => {
    const src = new Singer(line, { lead: 0, seed });
    src.excite = excitation(0);
    const inputs = [...frames(line, Math.ceil(src.frames / 240), 0, src.score, 4)];
    const rows = inputs.map(x => new Float32Array(40).fill(x ? -48 : -120));
    const saved = rows.map(row => row.slice());
    const pcm = cfg ? synthesize(src, inputs, rows, cfg) : filtered(src, inputs, rows, filters.f2);
    assert.deepEqual(rows, saved);
    assert.equal(pcm.length, src.frames);
    assert.ok(pcm.every(v => Math.abs(v) <= 1));
    return pcm;
  };
  const base = render(null);
  const outputs = new Set();
  for (const cfg of Object.values(sources)) {
    const pcm = render(cfg);
    assert.deepEqual(pcm.slice(0, 1200), base.slice(0, 1200));
    outputs.add(pcm.slice(2800, 2880).join());
  }
  assert.equal(outputs.size, 6);
  assert.deepEqual(render(sources.z4), render(sources.z4));
  assert.notDeepEqual(render(sources.z4), render(sources.z4, 23));
  const masked = (unvoiced, seed) => render({ ...sources.z5, unvoiced }, seed);
  const original = render(sources.z5), half = masked(.5), full = masked(1);
  assert.notDeepEqual(half.slice(0, 1200), original.slice(0, 1200));
  assert.notDeepEqual(full.slice(0, 1200), half.slice(0, 1200));
  assert.deepEqual(full.slice(2800), original.slice(2800));
  assert.deepEqual(half.slice(2800), original.slice(2800));
  assert.deepEqual(masked(1), full);
  assert.notDeepEqual(masked(1, 23).slice(0, 1200), full.slice(0, 1200));
  assert.throws(() => masked(.2), /noise power/);
});

test("both pitch settings cross with both planned noise powers", () => {
  assert.deepEqual(Object.keys(voicing), ["uv0", "uv1", "uv2", "uv3"]);
  assert.deepEqual(Object.values(voicing), ["x3", "rp2"].flatMap(pitch =>
    [1, .5].map(unvoiced => ({ pitch, unvoiced }))));
});

test("the scale fixes retain the neutral two-carrier signal and high register fallback", () => {
  const row = Float32Array.from({ length: 40 }, (_, j) => Math.max(-76, -32 - 6*Math.abs(j - 16)));
  const render = (scaleMode, pitch, voice = {}) => {
    const line = [[pitch, .12, "ɛ", { pitch: [pitch, pitch, pitch], onset: 0, coda: 0, gain: 1 }]];
    const source = new Singer(line, { lead: 0, breath: .52, effort: .63, ...voice });
    source.excite = excitation(0);
    return synthesize(source, Array(12).fill(true), Array(12).fill(row), { ...sources.z5, scaleMode });
  };
  const { t0, t4 } = controls;
  const scale = .91;
  const baseline = render(null, 55);
  for (const mode of [t0, t4]) {
    assert.deepEqual(render(mode, 55), baseline);
    assert.deepEqual(render(mode, 55, { curves: { scale: [[0, presets.lyric.scale]] } }), baseline);
  }
  assert.deepEqual(render(t0, 55, { scale }), render(t4, 55, { scale }));
  for (const pitch of [55, 63])
    assert.notDeepEqual(render(t0, pitch, { scale }), render(null, pitch, { scale }));
  assert.deepEqual(render(t4, 63, { scale }), render(null, 63, { scale }));
  const curve = { curves: { scale: [[0, presets.lyric.scale], [1, scale]] } };
  assert.notDeepEqual(render(t0, 55, curve), render(null, 55, curve));
});
