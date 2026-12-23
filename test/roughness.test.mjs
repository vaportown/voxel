import assert from "node:assert/strict";
import test from "node:test";
import { rate, render, Singer } from "../singer.mjs";

const note = [[57, 0.2, "ɑ"]];
const settings = { lead: 0, breath: 0, vibrato: 0 };
const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-9, x + " vs " + y);
const rms = (pcm) => Math.sqrt(pcm.reduce((s, x) => s + x * x, 0) / pcm.length);

// Project the central 100 ms onto one frequency through a Hann window.
function magnitude(pcm, frequency) {
  const length = rate / 10;
  let re = 0,
    im = 0;
  for (let i = 0; i < length; i++) {
    const phase = (2 * Math.PI * i * frequency) / rate;
    const x = pcm[length / 2 + i] * (1 - Math.cos((2 * Math.PI * i) / length));
    re += x * Math.cos(phase);
    im += x * Math.sin(phase);
  }
  return Math.hypot(re, im) / length;
}

test("alternating pulses add half harmonics without changing the score clock", () => {
  const [plain, mild, strong] = [0, 0.5, 1].map((roughness) => {
    const singer = new Singer(note, { ...settings, roughness });
    const pcm = new Float32Array(singer.frames);
    singer.read(pcm);
    assert.ok(pcm.every((v) => Number.isFinite(v) && Math.abs(v) <= 1));
    return { pcm, phase: singer.phase, rng: singer.rng };
  });
  assert.deepEqual(plain.pcm, render(note, settings));
  for (const take of [mild, strong]) {
    assert.equal(take.phase, plain.phase);
    assert.equal(take.rng, plain.rng);
    assert.equal(take.pcm.length, plain.pcm.length);
    assert.ok(Math.abs(rms(take.pcm) / rms(plain.pcm) - 1) < 0.1);
    assert.ok(magnitude(take.pcm, 220) > magnitude(take.pcm, 110));
  }
  for (const hz of [110, 330]) {
    assert.ok(magnitude(mild.pcm, hz) > 10 * magnitude(plain.pcm, hz));
    assert.ok(magnitude(strong.pcm, hz) > 1.3 * magnitude(mild.pcm, hz));
  }
});

test("control snapshots include the oldest partial hop and reject unseen samples", () => {
  const start = { breath: 0.1, effort: 0.3, scale: 1.1, roughness: 0 };
  const singer = new Singer(note, { lead: 0, ...start });
  assert.equal(singer.controlsAt(0), null);
  singer.read(new Float32Array(1));
  assert.deepEqual(singer.controlsAt(0), start);
  const target = { breath: 0.5, effort: 0.8, scale: 0.8, roughness: 0.9 };
  singer.set(target);
  singer.read(new Float32Array(719));
  assert.deepEqual(singer.controlsAt(0), start);
  assert.deepEqual(singer.controlsAt(59), start);
  const smoothed = singer.controlsAt(60);
  for (const k of Object.keys(start))
    close(smoothed[k], start[k] + 0.09 * (target[k] - start[k]));
  for (const i of [-1, 0.5, NaN, 720, 721])
    assert.equal(singer.controlsAt(i), null);
  singer.read(new Float32Array(61));
  assert.equal(singer.controlsAt(60), null);
  assert.deepEqual(singer.controlsAt(61), smoothed);
  assert.ok(singer.controlsAt(780).roughness > smoothed.roughness);
  singer.read(new Float32Array(720));
  assert.equal(singer.controlsAt(780), null);
  assert.deepEqual(singer.controlsAt(1500).roughness, singer.current.roughness);
  assert.equal(smoothed.roughness, 0.09 * target.roughness);
});

test("scale and roughness curves can be overridden independently", () => {
  const curves = {
    scale: [
      [0, 0.8],
      [1, 1.16],
    ],
    roughness: [
      [0, 1],
      [1, 0],
    ],
  };
  const singer = new Singer(note, { ...settings, curves });
  singer.read(new Float32Array(2401));
  close(singer.controlsAt(2400).scale, 0.98);
  close(singer.controlsAt(2400).roughness, 0.5);
  for (const roughness of [-1, 1.01, NaN, "0"])
    assert.throws(() => singer.set({ scale: 1, roughness }));
  singer.set({ roughness: 0 });
  singer.read(new Float32Array(60));
  close(singer.controlsAt(2460).roughness, 0.5 * 0.91);
  close(singer.controlsAt(2460).scale, 0.8 + 0.36 * (41 / 80));
  singer.set({ scale: 1.16 });
  singer.read(new Float32Array(60));
  const previous = singer.controlsAt(2460).scale;
  close(singer.controlsAt(2520).scale, previous + 0.09 * (1.16 - previous));
});

test("internal excitation receives the differentiated pulse and preserves block parity", () => {
  const options = { ...settings, roughness: 1, seed: 12 };
  const singer = new Singer(note, options);
  assert.throws(() => singer.set({ excite: 1 }));
  let prior = 0,
    calls = 0;
  singer.excite = function (sample, pulse, air, flow) {
    assert.equal(this, singer);
    assert.equal(this.position, calls++);
    assert.ok(Math.abs(air) <= 1 && flow >= 0 && flow <= 1);
    close(pulse, ((flow - prior) / this.inc) * 0.27 * this.pulseGain);
    prior = flow;
    return sample;
  };
  const out = new Float32Array(singer.frames);
  for (let i = 0; i < out.length; i += 127)
    singer.read(out.subarray(i, i + 127));
  assert.equal(calls, out.length);
  assert.deepEqual(out, render(note, options));
  const replaced = new Singer(note, settings);
  replaced.excite = () => 2;
  const one = new Float32Array(1);
  replaced.read(one);
  assert.equal(one[0], Math.fround(Math.tanh(2)));
});
