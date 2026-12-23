import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { nuclei } from "./lab-song.mjs";
import { entryFilters, entryTimes, smoothEntry } from "./lyric-entry.mjs";

function fixture(line, hz = 400) {
  const score = plan(line);
  const count = Math.round(score.seconds * rate);
  const clock = Float64Array.from({ length: count + 1 }, (_, i) => i * hz / rate);
  const pcm = Float32Array.from({ length: count }, (_, i) =>
    .3 * Math.sin(2 * Math.PI * clock[i + 1]) + .12 * Math.sin(Math.PI * clock[i + 1]));
  return { score, clock, pcm };
}

test("the entry filter removes alternating cycles at the selected depth and matches energy", () => {
  const line = [[67, .35, "mi"]];
  const { clock, pcm, score } = fixture(line);
  const saved = pcm.slice();
  const boundary = Math.round(score.phones[1].start * rate);
  const energy = values => values.reduce((sum, v) => sum + v * v, 0);
  function ratio(values) {
    let half = 0, fundamental = 0;
    for (let i = boundary - 1440; i < boundary - 480; i++) {
      half += values[i] * Math.sin(Math.PI * clock[i + 1]);
      fundamental += values[i] * Math.sin(2 * Math.PI * clock[i + 1]);
    }
    return half / fundamental;
  }
  assert.deepEqual(Object.keys(entryFilters), ["sonorant", "gentleEntry", "fullEntry"]);
  for (const [name, config] of Object.entries(entryFilters)) {
    const out = smoothEntry(line, pcm, clock, config);
    assert.ok(out instanceof Float32Array && out !== pcm && out.length === pcm.length);
    assert.ok(Math.abs(ratio(out) - (name === "gentleEntry" ? .2 : 0)) < 1e-5);
    assert.ok(Math.abs(energy(out) / energy(pcm) - 1) < 1e-6);
    const attack = out.slice(boundary, boundary + 720);
    assert.equal(attack.some((v, i) => v !== pcm[boundary + i]), name !== "sonorant");
    assert.deepEqual(out.slice(boundary + 720), pcm.slice(boundary + 720));
  }
  assert.deepEqual(pcm, saved);
});

test("only linked high sonorant onsets change, including in a cluster before a tie", () => {
  const line = [[53, .4, "ni"], [null, .1, ""], [67, .4, "slɑ"], [69, .25, "-"],
    [67, .3, "si"], [67, .4, "tʊn"], [67, .3, "i"]];
  const { score, clock, pcm } = fixture(line);
  const liquid = score.phones.find(p => p.symbol === "l");
  assert.deepEqual(entryTimes(line), [score.notes[0].start + .01, score.notes[1].start + .01]);
  const out = smoothEntry(line, pcm, clock, entryFilters.fullEntry);
  assert.notDeepEqual(out, pcm);
  for (let i = 0; i < pcm.length; i++) {
    if (i / rate < liquid.start || i / rate >= liquid.end + .03) assert.equal(out[i], pcm[i]);
  }
  for (const group of nuclei(score).values())
    for (const { windows } of group.notes)
      for (const i of windows) assert.deepEqual(out.slice(i, i+960), pcm.slice(i, i+960));
});

test("preserve low oscillator rates and reject mismatched clocks and settings", () => {
  const line = [[65, .4, "ɹu"]];
  const { clock, pcm } = fixture(line, 200);
  assert.deepEqual(smoothEntry(line, pcm, clock, entryFilters.fullEntry), pcm);
  assert.throws(() => smoothEntry(line, pcm, clock.slice(1), entryFilters.fullEntry), /clock/);
  assert.throws(() => smoothEntry(line, pcm, clock, { attack: true, amount: 3 }), /smoothing/);
});
