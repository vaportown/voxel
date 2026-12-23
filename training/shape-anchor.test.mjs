import assert from "node:assert/strict";
import test from "node:test";
import { rate } from "../singer.mjs";
import { anchor } from "./shape-anchor.mjs";

test("anchoring respects phase, edges, low notes and vowel power", () => {
  const pcm = Float32Array.from({ length: 9600 }, (_, i) =>
    -.04*Math.sin(2*Math.PI*400*i/rate) + .22*Math.cos(2*Math.PI*800*i/rate));
  const groups = new Map([[0, { start: 0, end: .4, notes: [{ windows: [2400] }] }]]);
  const cycles = hz => Float64Array.from({ length: pcm.length+1 }, (_, i) => i*hz/rate);
  assert.deepEqual(anchor(pcm, cycles(220), groups, .1), pcm);
  const energy = x => x.slice(2400, 3360).reduce((a, v) => a + v*v, 0);
  let previous = .04;
  for (const power of [.03, .1]) {
    const out = anchor(pcm, cycles(400), groups, power);
    assert.deepEqual(out.slice(0, 720), pcm.slice(0, 720));
    assert.deepEqual(out.slice(-720), pcm.slice(-720));
    assert.ok(Math.abs(energy(out) / energy(pcm) - 1) < 1e-6);
    let level = 0;
    for (let i = 2400; i < 3360; i++) level -= out[i]*Math.sin(2*Math.PI*400*i/rate);
    assert.ok(level/480 > previous);
    previous = level/480;
  }
});
