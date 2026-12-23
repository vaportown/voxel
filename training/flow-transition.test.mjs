import assert from "node:assert/strict";
import test from "node:test";
import { rate, Singer } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { maskedCarriers } from "./shape-oracle.mjs";
import { transitionCarrier, transitions } from "./flow-transition.mjs";

const energy = samples => samples.reduce((sum, s) => sum + s * s, 0);

function fixture() {
  const { line, guesses } = speech("Please put the box on the table.");
  assert.deepEqual(guesses, []);
  const singer = new Singer(line);
  const { frames, score: { phones } } = singer;
  const physical = new Float32Array(frames), noise = new Float32Array(frames);
  const cycles = new Float64Array(frames), phone = [];
  let wraps = 0, last = 0;
  singer.excite = function (output, pulse, white, flow) {
    const i = this.position, p = phones[this.pi];
    if (this.phase < last) wraps++;
    cycles[i] = wraps + this.phase;
    last = this.phase;
    noise[i] = white * (.06 + .06 * flow);
    if (i % 120 === 0)
      phone.push(i / rate < p.start || i / rate >= p.end || p.voice ? 1 : 0);
    return output;
  };
  singer.read(physical);
  const { phoneNoise: carrier } = maskedCarriers(physical, { phone, measured: phone }, phones, 91);
  return { carrier, physical, noise, cycles, phones };
}

test("voicing and aspiration change separate samples on a planned speech line", () => {
  const input = fixture(), saved = structuredClone(input);
  const { carrier, phones } = input;
  const takes = Object.values(transitions).map(config => transitionCarrier(input, config));
  assert.deepEqual(input, saved);
  for (const [i, pcm] of takes.entries()) {
    assert.equal(pcm.length, carrier.length);
    assert.ok(pcm.every(v => Math.abs(v) <= 1));
    assert.notDeepEqual(pcm, carrier);
    for (const earlier of takes.slice(0, i)) assert.notDeepEqual(pcm, earlier);
    assert.ok(Math.abs(energy(pcm) / energy(carrier) - 1) < 1e-6);
  }
  const [voiced, aspirated, both] = takes;
  for (let i = 0; i < carrier.length; i++) {
    if (voiced[i] !== carrier[i]) assert.equal(aspirated[i], carrier[i]);
    assert.equal(both[i], voiced[i] === carrier[i] ? aspirated[i] : voiced[i]);
  }
  const release = phones.find(p => p.aspirated);
  const split = Math.ceil(release.end * rate);
  assert.ok(aspirated.subarray(split, split + 120).some((x, j) => x !== carrier[split + j]));
  assert.deepEqual(aspirated.subarray(split + 300, split + 900), carrier.subarray(split + 300, split + 900));
  const closure = phones.find(p => p.symbol === "b" && !p.burst);
  const first = Math.ceil(closure.start * rate), end = Math.ceil(closure.end * rate);
  assert.notDeepEqual(voiced.subarray(first, end), carrier.subarray(first, end));
  assert.deepEqual(transitionCarrier(input, transitions.tr2), both);
});

test("a break, rest, damped release, or absent aspiration prevents a noise tail", () => {
  const input = fixture();
  const i = input.phones.findIndex(p => p.aspirated);
  const [p, q] = input.phones.slice(i, i + 2);
  for (const phones of [
    [{ ...p, linked: false }, q], [p, { ...q, start: q.start + .005 }],
    [{ ...p, damped: true }, q], [{ ...p, aspirated: false }, q], [p],
  ]) {
    assert.deepEqual(transitionCarrier({ ...input, phones }, transitions.tr1), input.carrier);
  }
});

test("a silent region stays silent and invalid controls fail", () => {
  const input = fixture();
  input.carrier.fill(0);
  assert.deepEqual(transitionCarrier(input, transitions.tr3), input.carrier);
  assert.throws(() => transitionCarrier(input, { voicing: NaN, aspiration: 0 }));
  assert.throws(() => transitionCarrier(input, { voicing: 0, aspiration: 1.1 }));
  assert.throws(() => transitionCarrier({ ...input, cycles: [] }, transitions.tr0));
});
