import assert from "node:assert/strict";
import test from "node:test";
import { vowel } from "../plan.mjs";
import { Singer, rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { flowCarrier, glottal } from "./flow-source.mjs";

function utterance() {
  const { line, guesses } = speech("Please put the box on the table.");
  assert.deepEqual(guesses, []);
  const source = new Singer(line);
  const { frames } = source;
  const carrier = new Float32Array(frames), cycles = new Float64Array(frames);
  const noise = new Float32Array(frames), pulseGain = new Float32Array(frames);
  let wraps = 0, prior = 0;
  source.excite = function (output, pulse, air, flow) {
    if (this.phase < prior) wraps++;
    prior = this.phase;
    cycles[this.position] = wraps + prior;
    noise[this.position] = air * .06 * (1 + flow);
    pulseGain[this.position] = this.pulseGain;
    return output;
  };
  source.read(carrier);
  return { carrier, noise, pulseGain, cycles, phones: source.score.phones };
}

test("voiced excitation retains timing, gaps, closures, bursts, and frication", () => {
  const input = utterance();
  const original = input.carrier.slice(), results = [];
  assert.deepEqual(Object.keys(glottal), ["fs0", "fs1", "fs2", "fs3"]);
  const eligible = new Uint8Array(original.length);
  for (const p of input.phones) {
    const value = p.symbol in vowel ? 1 : "mnŋɹlwj".includes(p.symbol) ? 2 : 0;
    eligible.fill(value, Math.ceil(p.start * rate), Math.ceil(p.end * rate));
  }
  for (const config of Object.values(glottal)) {
    const pcm = flowCarrier(input, config);
    assert.ok(pcm instanceof Float32Array && pcm.length === original.length);
    assert.ok(pcm.every(x => Math.abs(x) <= 1));
    assert.deepEqual(pcm, flowCarrier(input, config));
    assert.ok(pcm.some((x, i) => eligible[i] === 1 && x !== original[i]));
    assert.equal(pcm.some((x, i) => eligible[i] === 2 && x !== original[i]), config.sonorants);
    assert.ok(pcm.every((x, i) => eligible[i] || x === original[i]));
    for (const previous of results) assert.ok(pcm.some((x, i) => x !== previous[i]));
    results.push(pcm);
  }
  assert.deepEqual(input.carrier, original);
});

function steady() {
  const n = rate / 2;
  return {
    carrier: new Float32Array(n).fill(.1),
    cycles: Float64Array.from({ length: n }, (_, i) => i / 120),
    noise: new Float32Array(n),
    phones: [{ symbol: "i", voice: 1, start: 0, end: .5 }],
  };
}

test("the airflow derivative has zero cycle mean and preserves period and roughness", () => {
  const input = steady();
  const pulseGain = Float32Array.from(input.cycles, t => Math.floor(t) % 2 ? .5 : 1);
  for (const config of Object.values(glottal)) {
    const pcm = flowCarrier(input, config);
    const rough = flowCarrier({ ...input, pulseGain }, config);
    const from = rate / 4;
    const cycle = pcm.subarray(from, from + 120);
    assert.ok(Math.abs(cycle.reduce((s, v) => s + v, 0) / 120) < 1e-6);
    assert.ok(Math.abs(Math.sqrt(cycle.reduce((s, v) => s + v*v, 0) / 120) - .1) < .002);
    for (let i = from; i < from + 120; i++) {
      assert.ok(Math.abs(pcm[i] - pcm[i + 120]) < 1e-6);
      assert.ok(Math.abs(rough[i] - 2 * rough[i + 120]) < 1e-6);
    }
  }
});

test("aspiration follows flow, silence stays silent, and invalid inputs fail", () => {
  const input = steady(), config = glottal.fs1;
  const dry = flowCarrier(input, config);
  input.noise.fill(.08);
  const wet = flowCarrier(input, config);
  const at = rate / 4;
  assert.equal(wet[at], dry[at]);
  assert.ok(Math.abs(wet[at + 54] - dry[at + 54]) > .0005);
  input.carrier.fill(0);
  assert.ok(flowCarrier(input, config).every(x => x === 0));
  assert.throws(() => flowCarrier({ ...input, noise: [] }, config), /input/);
  assert.throws(() => flowCarrier(input, { ...config, close: .3 }), /parameters/);
  input.cycles[at] = NaN;
  assert.throws(() => flowCarrier(input, config), /phase/);
});
