import assert from "node:assert/strict";
import test from "node:test";
import { frames } from "../contour.mjs";
import { excitation } from "../quality.mjs";
import { Singer } from "../singer.mjs";
import { filtered, filters } from "./phase-filter.mjs";
import { sources, splitPower, synthesize } from "./shape-source.mjs";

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
});
