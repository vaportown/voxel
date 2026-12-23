import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { families } from "./shape-render.mjs";
import { differences, fit, measure, windows } from "./stop-wave-fit.mjs";
import {
  adjoint, applyWave, backwardStop, bands, decompose, points, prepareStop,
  renderStop, stops, symbols, validateWave, wave,
} from "./stop-wave.mjs";

const curve = value => Array.from({ length: points }, () => Array(bands).fill(value));
const sum = a => a.reduce((s, x) => s+x, 0);
const planned = text => plan(speech(text).line);
function fixture(text) {
  const score = planned(text), [event] = stops(score);
  // Deterministic broadband input with energy in every band.
  const pcm = Float32Array.from({ length: Math.round(score.seconds * 24000) },
    (_, i) => .07 * Math.sin(i*i*1.249) + .04 * Math.sin(i/17));
  return { pcm, event, clock: windows(pcm, event), patch: prepareStop(pcm, event) };
}

test("symmetric band decomposition sums to the signal and has the advertised adjoint", () => {
  const x = Float64Array.from({ length: 103 }, (_, i) => Math.cos(i*.311));
  const channels = decompose(x, 0, x.length);
  const g = channels.map((c, b) => c.map((_, i) => Math.sin(b+.113*i)));
  const dot = (a, b) => sum(a.map((v, i) => v*b[i]));
  for (const [i, v] of x.entries()) assert.ok(Math.abs(sum(channels.map(c => c[i]))-v) < 1e-12);
  assert.ok(Math.abs(sum(channels.map((c, i) => dot(c, g[i]))) - dot(x, adjoint(g))) < 1e-10);
});

test("waveform gradients match finite differences after final filtering on both clocks", () => {
  for (const text of ["/ˈpi/.", "/ˈiːb/."]) {
    const { pcm, clock, patch } = fixture(text), out = pcm.slice();
    const gains = curve(.5), d = curve(0);
    d[2][1] = .3;
    d[5][4] = .7;
    d[8][6] = -.2;
    renderStop(pcm, out, patch, gains);
    const gradient = backwardStop(patch, gains, out, measure(out, clock).backward(d));
    for (const [k, b] of [[2, 1], [5, 4], [8, 6], [4, 3]]) {
      function value(change) {
        gains[k][b] = .5 + change;
        renderStop(pcm, out, patch, gains);
        const { values } = measure(out, clock);
        return sum(values.map((row, j) => sum(row.map((v, h) => v*d[j][h]))));
      }
      const slope = (value(.01)-value(-.01))/.02;
      gains[k][b] = .5;
      assert.ok(Math.abs(slope-gradient[k][b]) < .0001, [text, k, b, gradient[k][b], slope].join(" "));
    }
  }
});

test("all six contrasts ignore a shared shift and train only from matched groups", () => {
  const batch = symbols.map((stop, i) => ({ stop, side: "onset", nucleus: "i", target: curve(i), values: curve(7+i) }));
  const pairs = new Set();
  for (const g of differences(batch, pair => pairs.add(pair))) assert.deepEqual(g, curve(0));
  assert.equal(pairs.size, 6);
  batch[1].target = curve(3);
  const gradients = differences(batch);
  assert.ok(gradients[1][0][0] < 0 && gradients[0][0][0] > 0);
  batch[0].nucleus = "aɪ";
  assert.throws(() => differences(batch), /quartet/);
  assert.throws(() => fit([]));
});

test("fit reduces a planted release mismatch on synthesized samples", () => {
  const group = symbols.map((stop, j) => {
    const data = fixture("/ˈ" + stop + "i/.");
    const { pcm, patch, clock, event } = data, out = pcm.slice();
    const gains = curve(0);
    for (let k = 3; k < 7; k++) gains[k].fill(1.5-j);
    renderStop(pcm, out, patch, gains);
    return { ...data, ...event, target: measure(out, clock).values };
  });
  const fitted = fit([group]);
  const model = validateWave({ version: 1, onset: fitted, coda: fitted });
  function loss(mode) {
    let total = 0;
    differences(group.map(r => {
      const out = mode ? applyWave(r.pcm, [r.event], model, mode) : r.pcm;
      return { ...r, values: measure(out, r.clock).values };
    }), (_, k, err) => { if (k >= 3 && k < 7) total += Math.abs(err); });
    return total;
  }
  assert.ok(loss(wave.sw1) < loss(wave.sw0) && loss(wave.sw0) < loss(null));
  fitted.final.p[4][0] = Infinity;
  assert.throws(() => validateWave(model));
});

test("edits stay inside disjoint samples, keep controls intact, and exclude singing", () => {
  for (const id of Object.keys(wave))
    for (const [key, family] of Object.entries(families))
      if (key !== "wave") assert.ok(!Object.hasOwn(family, id));
  const { pcm, event, patch } = fixture("/ˈkæ/.");
  const model = { onset: { final: { k: curve(2) } } };
  const out = applyWave(pcm, [event], model, wave.sw1);
  assert.notDeepEqual(out, pcm);
  assert.deepEqual(out.slice(0, patch.start), pcm.slice(0, patch.start));
  assert.deepEqual(out.slice(patch.end), pcm.slice(patch.end));
  const release = applyWave(pcm, [event], model, wave.sw2);
  assert.deepEqual(release.slice(Math.ceil(24000*event.finish)), pcm.slice(Math.ceil(24000*event.finish)));
  assert.throws(() => applyWave(pcm, [event, event], model, wave.sw1));
  assert.equal(stops(planned("/pæb/ /tik/.")).length, 4);
  for (const score of [planned("/spaɪ/ /æmp/."), plan([[60, 1, "pæt"]])])
    assert.equal(applyWave(pcm, stops(score), model, wave.sw1), pcm);
});
