import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { singCase, singingCases, singingNames, sungMetrics } from "./crossover.mjs";

test("the 16 lyrics repeat at both registers and durations with the final tie", () => {
  const cases = singingCases();
  assert.equal(cases.length, 64);
  assert.equal(new Set(cases.map((row) => row.text)).size, 16);
  for (const [i, { text, pitch, ms, line }] of cases.entries()) {
    assert.equal(text, cases[i % 16].text);
    assert.equal(pitch, i < 32 ? 53 : 65);
    assert.equal(ms, i % 32 < 16 ? 270 : 560);
    assert.equal(line[0][0], pitch);
    assert.ok(line.slice(0, -1).every((note) => note[1] === ms / 1000));
    assert.deepEqual(line.at(-1), [line.at(-2)[0] - 2, ms / 1000 * 0.7, "-"]);
  }
});

test("crossovers exchange the edge and core predictions on the same carrier", () => {
  const line = [[60, 0.3, "kaɪ"]];
  const [speech, song, speechEdges, songEdges] = singingNames.map((name) => singCase(line, name));
  const same = (a, b, t) => {
    const start = Math.round(t * rate);
    return a.subarray(start, start + 240).every((v, i) => v === b[start + i]);
  };
  for (const t of [0.17, 0.35]) assert.ok(!same(speech, song, t));
  assert.ok(same(speechEdges, speech, 0.17));
  assert.ok(same(songEdges, song, 0.17));
  assert.ok(same(speechEdges, song, 0.35));
  assert.ok(same(songEdges, speech, 0.35));
  assert.throws(() => singCase(line, "unknown"), /condition/);
});

test("a steady sine has the expected pitch, level and small adjacent changes", () => {
  const line = [[69, 0.4, "ɑ"]];
  const size = Math.round(plan(line).seconds * rate);
  const wave = (hz) => Float32Array.from({ length: size },
    (_, i) => 0.5 * Math.sin(2 * Math.PI * hz * i / rate));
  const result = sungMetrics(line, wave(440));
  assert.ok(result.frames > 1);
  assert.ok(result.pitchMaeCents < 1 && result.periodicity > 0.99);
  assert.ok(Math.abs(result.sustainDb + 9.03) < 0.1 && result.rippleDb < 0.1);
  assert.ok(Math.abs(sungMetrics(line, wave(440 * 2 ** (1 / 12))).pitchMaeCents - 100) < 1);
  assert.throws(() => sungMetrics(line, new Float32Array(1)), /duration/);
});
