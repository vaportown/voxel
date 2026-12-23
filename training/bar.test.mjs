import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../tract.mjs";
import { applyBar, bars } from "./bar.mjs";

const tau = 2 * Math.PI;
function fixture(ipa = "zɪ", prior = "it") {
  const speech = { pitch: [60, 60, 60], gain: 1 };
  const { phones } = plan([
    [60, .12, prior, { ...speech, onset: 0, coda: .05 }],
    [60, .18, ipa, { ...speech, onset: .06, coda: 0 }],
  ], 0);
  const p = phones.at(-2);
  const begin = Math.ceil(p.start * rate), end = Math.ceil(p.end * rate);
  const cycles = Float64Array.from({ length: .3 * rate }, (_, i) =>
    166 * (i / rate) + 120 * (i / rate) ** 2);
  const tone = i => .26 * Math.sin(tau * cycles[i] + 1.7) + .12 * Math.cos(2 * tau * cycles[i] - .6);
  const jet = i => .05 * Math.sin(tau * 6000 * i / rate);
  const pcm = Float32Array.from(cycles, (_, i) => i < begin ? 0 : i < end ? jet(i) : tone(i));
  return { pcm, cycles, phones, begin, end };
}

test("the two harmonics follow the vowel phase through a pitch glide and leave the jet intact", () => {
  for (const ipa of ["zɪ", "vu", "ðə"]) {
    const { pcm, cycles, phones, begin, end } = fixture(ipa);
    const saved = pcm.slice();
    for (const config of Object.values(bars)) {
      const out = pcm.slice();
      assert.equal(applyBar(out, cycles, phones, config), out);
      assert.deepEqual(out.slice(0, begin), saved.slice(0, begin));
      assert.deepEqual(out.slice(end), saved.slice(end));
      let err = 0, peakStep = 0, prev = 0;
      for (let i = begin; i < end; i++) {
        const d = out[i] - saved[i];
        peakStep = Math.max(peakStep, Math.abs(d - prev));
        prev = d;
        if (i < end - .036 * rate || i >= end - .010 * rate) continue;
        const expected = config.level * (.26 * Math.sin(tau * cycles[i] + 1.7)
          + .06 * Math.cos(2 * tau * cycles[i] - .6));
        err = Math.max(err, Math.abs(d - expected));
      }
      assert.ok(err < .003, String(err));
      assert.ok(peakStep < .02);
      assert.equal(prev, 0);
    }
  }
});

test("context settings isolate consonant joins and skip rests, dry IPA, and singing", () => {
  const { pcm, cycles, phones } = fixture("zɪ", "il");
  assert.notDeepEqual(applyBar(pcm.slice(), cycles, phones, bars.vb0), pcm);
  assert.deepEqual(applyBar(pcm.slice(), cycles, phones, bars.vb2), pcm);
  for (const ipa of ["sɪ", "fɪ", "θɪ", "zɜ", "vɪ̃", "ðn̩"]) {
    const sample = fixture(ipa);
    assert.deepEqual(applyBar(sample.pcm.slice(), cycles, sample.phones, bars.vb1), sample.pcm);
  }
  const [p, q] = phones.slice(-2);
  for (const events of [
    [p], [{ ...p, linked: false }, q], [p, { ...q, start: q.start + .005 }],
    plan([[60, .18, "zɪ"]], .18).phones,
  ]) assert.deepEqual(applyBar(pcm.slice(), cycles, events, bars.vb1), pcm);
});

test("silence, strong voicing, invalid clocks, and near-rail samples", () => {
  const { pcm, cycles, phones, begin, end } = fixture();
  const quiet = pcm.slice().fill(0, begin, end);
  const mute = pcm.slice().fill(0, end);
  const voiced = pcm.slice();
  for (let i = begin; i < end; i++) voiced[i] = .35 * Math.sin(tau * cycles[i]);
  for (const input of [quiet, mute, voiced])
    assert.deepEqual(applyBar(input.slice(), cycles, phones, bars.vb1), input);
  assert.throws(() => applyBar(pcm, [], phones, bars.vb0));
  assert.throws(() => applyBar(pcm, cycles, phones, { level: Infinity }));
  const broken = cycles.slice();
  broken[end - 400] = NaN;
  assert.deepEqual(applyBar(pcm.slice(), broken, phones, bars.vb1), pcm);
  for (let i = end - 720; i < end - 700; i++) pcm[i] = i % 2 ? .999 : -.999;
  const result = applyBar(pcm.slice(), cycles, phones, bars.vb1);
  assert.notDeepEqual(result, pcm);
  assert.ok(result.every(x => Math.abs(x) < 1));
});
