import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../tract.mjs";
import { applyJet, jets } from "./jet.mjs";

const tau = 2 * Math.PI;
const energy = x => x.reduce((sum, v) => sum + v * v, 0);
const allOff = { dip: false, timing: false, level: false };

function fixture(stop = "t", onset = "s", nucleus = "i") {
  const speech = { pitch: [60, 60, 60], gain: 1 };
  const { phones } = plan([
    [60, .14, "a" + stop, { ...speech, onset: 0, coda: .06 }],
    [60, .18, onset + nucleus, { ...speech, onset: .08, coda: 0 }],
  ], .02);
  const start = Math.ceil(phones.at(-3).start * rate);
  const join = Math.ceil(phones.at(-2).start * rate);
  const end = Math.ceil(phones.at(-2).end * rate);
  const cycles = Float64Array.from({ length: .36 * rate }, (_, i) => 200 * i / rate);
  const bass = i => .12 * Math.sin(tau * cycles[i]);
  const pcm = Float32Array.from(cycles, (_, i) => {
    if (i < .02 * rate || i >= .34 * rate) return 0;
    return bass(i) + (i >= start && i < end ? .08 * Math.cos(tau * 6000 * i / rate) : 0);
  });
  return { pcm, cycles, phones, start, join, end, bass };
}

test("all combinations isolate the release and fricative, with equal power before the level change", () => {
  for (const stop of ["p", "t", "k", "d"]) for (const onset of ["s", "z"]) {
    const { pcm, cycles, phones, start, join, end } = fixture(stop, onset);
    const saved = structuredClone({ cycles, phones });
    const takes = [];
    for (const config of Object.values(jets)) {
      const out = pcm.slice();
      assert.equal(applyJet(out, cycles, phones, config), out);
      assert.deepEqual(out.slice(0, config.dip ? start + 96 : join), pcm.slice(0, config.dip ? start + 96 : join));
      assert.deepEqual(out.slice(end), pcm.slice(end));
      assert.notDeepEqual(out, pcm);
      for (const prev of takes) assert.notDeepEqual(out, prev);
      takes.push(out);
      if (!config.level) assert.ok(Math.abs(energy(out) / energy(pcm) - 1) < 1e-7);
      else if (onset === "s") assert.ok(energy(out) > energy(pcm));
      else assert.ok(energy(out) < energy(pcm));
    }
    assert.deepEqual({ cycles, phones }, saved);
  }
});

test("the dip, turbulence timing, and level have distinct effects above the voicing band", () => {
  for (const onset of ["s", "z"]) {
    const { pcm, cycles, phones, join, end, bass } = fixture("t", onset);
    const run = config => applyJet(pcm.slice(), cycles, phones, config);
    const dip = run(jets.jt0), timing = run(jets.jt1), level = run(jets.jt2);
    assert.ok(Math.abs(dip[join] - bass(join)) < .02);
    const early = join + 480, late = end - 480;
    const first = Math.abs(timing[early] - bass(early)), last = Math.abs(timing[late] - bass(late));
    assert.ok(onset === "s" ? last > first * 1.9 : first > last * 1.9);
    const gain = 10 ** ((onset === "s" ? 4 : -4) / 20);
    for (let i = early; i < late; i++) {
      const expected = bass(i) + gain * (pcm[i] - bass(i));
      assert.ok(Math.abs(level[i] - expected) < .0001);
    }
  }
});

test("bypass breaks, rests, other IPA, singing, and silent or clipping regions", () => {
  for (const fixtureArgs of [["t", "s", "ɜ"], ["t", "s", "ĩ"], ["p", "f"], ["l", "z"]]) {
    const { pcm, cycles, phones } = fixture(...fixtureArgs);
    assert.deepEqual(applyJet(pcm.slice(), cycles, phones, jets.jt6), pcm);
  }
  const { pcm, cycles, phones, start, end } = fixture();
  const [prev, p, next] = phones.slice(-3);
  for (const region of [
    [prev, p], [{ ...prev, linked: false }, p, next],
    [{ ...prev, damped: false }, p, next], [prev, { ...p, start: p.start + .01 }, next],
    [prev, { ...p, group: prev.group }, { ...next, group: prev.group }],
    plan([[60, .14, "at"], [60, .18, "si"]], .02).phones,
  ]) assert.deepEqual(applyJet(pcm.slice(), cycles, region, jets.jt6), pcm);
  const quiet = pcm.slice().fill(0, start, end);
  assert.deepEqual(applyJet(quiet.slice(), cycles, phones, jets.jt6), quiet);
  const loud = pcm.map((x, i) => i >= start && i < end ? .85 * Math.cos(Math.PI * i / 2) : x);
  assert.deepEqual(applyJet(loud.slice(), cycles, phones, jets.jt2), loud);
  assert.deepEqual(applyJet(pcm.slice(), cycles, phones, allOff), pcm);
  assert.throws(() => applyJet(pcm, [], phones, jets.jt0));
  assert.throws(() => applyJet(pcm, cycles, phones, {}));
});
