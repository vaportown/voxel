import assert from "node:assert/strict";
import test from "node:test";
import { analyze } from "../trajectory.mjs";
import { carriers, compare, project } from "./phase-oracle.mjs";

test("the pulse train follows F0 and becomes the noise control without voicing", () => {
  const track = { start: 0, step: 0.005, hz: Array(30).fill(200) };
  const { pulse, noise } = carriers(2400, track);
  const amplitude = (hz) => {
    let sum = 0;
    for (let i = 600; i < 2400; i++) sum += pulse[i] * Math.cos(2 * Math.PI * i * hz / 24000);
    return Math.abs(sum);
  };
  assert.ok(amplitude(200) > 10 * amplitude(100));
  assert.deepEqual(carriers(2400, track).pulse, pulse);
  track.hz.fill(0);
  assert.deepEqual(carriers(2400, track).pulse, noise);
  track.hz[1] = NaN;
  assert.throws(() => carriers(2400, track), /pitch/);
});

test("self projection retains the original envelope and changes less than a noise carrier", () => {
  const pcm = Float32Array.from({ length: 2403 }, (_, i) => 0.3 * Math.sin(i * Math.PI / 60));
  const bands = analyze(pcm);
  const copy = project(pcm, bands);
  const noise = carriers(pcm.length, { start: 0, step: 0.005, hz: [0] }).noise;
  const a = compare(copy, bands), b = compare(project(noise, bands), bands);
  assert.equal(copy.length, pcm.length);
  assert.equal(a.bands, b.bands);
  assert.ok(a.bandMaeDb < b.bandMaeDb && a.bandMaeDb < 0.2);
  assert.ok(copy.every((v, i) => Math.abs(v - pcm[i]) < 0.002));
});
