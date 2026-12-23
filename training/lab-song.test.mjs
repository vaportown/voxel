import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { songCases, songMetrics, songNames, singVariants } from "./lab-song.mjs";

const read = (name) => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
function triples(line) {
  const words = line.toLowerCase().match(/[a-z]+(?:'[a-z]+)*/g) ?? [];
  return words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
}

test("new lyrics avoid earlier triples and repeat the four score settings", () => {
  const earlier = [
    ...["challenge", "confirm", "generalization", "conversation", "extended", "unseen",
      "novel", "coda-lines", "contact-lines"].flatMap(read).map((r) => r.text),
    ...read("corpus").map((r) => r.words.map((w) => w.word).join(" ")),
    ...read("heldout"),
    ...["phrases", "search-lines"].flatMap((name) =>
      Object.values(read(name)).flatMap((split) => Object.values(split).flat())),
  ];
  const used = new Set(earlier.flatMap(triples));
  const lyrics = read("lab-lyrics");
  assert.equal(lyrics.length, 12);
  for (const line of lyrics) {
    for (const triple of triples(line)) {
      assert.ok(!used.has(triple), triple);
      used.add(triple);
    }
  }
  const cases = songCases();
  assert.equal(cases.length, 48);
  for (const [i, { text, pitch, ms, line }] of cases.entries()) {
    assert.equal(text, lyrics[i % 12]);
    assert.equal(pitch, i < 24 ? 53 : 65);
    assert.equal(ms, i % 24 < 12 ? 270 : 560);
    assert.deepEqual(line.at(-1), [line.at(-2)[0] - 2, 0.7 * (ms / 1000), "-"]);
  }
});

test("a wrong octave survives pitch estimation in both directions", () => {
  const line = [[69, 0.4, "i"]];
  const length = Math.round(plan(line).seconds * rate);
  for (const hz of [220, 440, 880]) {
    const wave = Float32Array.from({ length }, (_, i) =>
      0.5 * Math.sin(2 * Math.PI * hz * i / rate));
    const result = songMetrics(line, wave);
    const octave = Number(hz !== 440);
    assert.equal(result.octaveRate, octave);
    assert.equal(result.voicedFraction, 1);
    assert.ok(Math.abs(result.pitchMaeCents - 1200 * octave) < 2);
    assert.ok(result.rippleDb < 0.2 && Math.abs(result.sustainDb + 9.03) < 0.1);
  }
});

test("the three blends keep the same onset, duration and sustained level", () => {
  const line = [[60, 0.45, "kaɪ"]];
  const variants = singVariants(line);
  assert.deepEqual(Object.keys(variants), songNames);
  const { song } = variants;
  assert.equal(song.pcm.length, Math.round(plan(line).seconds * rate));
  for (const name of ["speechCore", "halfCore"]) {
    const { pcm, metrics } = variants[name];
    assert.equal(pcm.length, song.pcm.length);
    assert.deepEqual(pcm.subarray(0, rate / 5), song.pcm.subarray(0, rate / 5));
    assert.ok(pcm.some((x, i) => x !== song.pcm[i]));
    assert.ok(Math.abs(metrics.sustainDb - song.metrics.sustainDb) < 0.01);
    assert.equal(metrics.frames, song.metrics.frames);
  }
});
