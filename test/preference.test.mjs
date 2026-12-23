import assert from "node:assert/strict";
import test from "node:test";
import { balance, readTrials, score } from "../compare.mjs";

const wav = "data:audio/wav;base64,UklGRg==";
const prompt = { text: "It's coming home.", kokoro: wav, voxel: wav };
const prompts = [prompt, { ...prompt, text: "Under the stars." }];
const order = [
  { index: 1, A: "voxel", B: "kokoro" },
  { index: 0, A: "kokoro", B: "voxel" },
];
const plays = { A: 2, B: 1 };

test("a seeded round balances first listens and uses every sentence once", () => {
  for (const count of [1, 2, 7, 8, 21]) {
    const original = balance(count, 64109);
    assert.deepEqual(original, balance(count, 64109));
    assert.deepEqual(
      original.map((r) => r.index).sort((a, b) => a - b),
      Array.from({ length: count }, (_, i) => i),
    );
    const first = original.filter((r) => r.A === "voxel").length;
    assert.equal(Math.abs(count - 2 * first), count % 2);
    for (const row of original)
      assert.deepEqual([row.A, row.B].sort(), ["kokoro", "voxel"]);
  }
  assert.notDeepEqual(balance(8, 42), balance(8, 29071));
  assert.notEqual(balance(1, 1)[0].A, balance(1, 33000)[0].A);
  assert.throws(() => balance(0, 42));
  assert.throws(() => balance(8, NaN));
});

test("only local WAV data with a reference sentence can reach playback", () => {
  assert.deepEqual(readTrials("[]"), []);
  assert.deepEqual(readTrials(JSON.stringify(prompts)), prompts);
  for (const row of [
    null,
    { ...prompt, text: " " },
    { ...prompt, voxel: null },
    { ...prompt, kokoro: "https://example.org/clip.wav" },
    { ...prompt, voxel: "data:text/plain;base64,YQ==" },
    { ...prompt, kokoro: wav + "#fragment" },
  ])
    assert.throws(() => readTrials(JSON.stringify([row])));
});

test("preference follows assignment while transcription belongs only to A", () => {
  const report = score(prompts, order, [
    { choice: "A", plays, transcript: "UNDER the stars!" },
    { choice: "B", plays, transcript: "It’s heading home now." },
  ]);
  assert.deepEqual(report.totals, { kokoro: 0, voxel: 2, tie: 0 });
  assert.deepEqual(report.transcripts, {
    kokoro: { sentences: 1, words: 3, edits: 2 },
    voxel: { sentences: 1, words: 3, edits: 0 },
  });
  assert.deepEqual(report.pairs.map((p) => p.index), [1, 0]);
  assert.deepEqual(report.pairs[0].plays, plays);
});

test("the contacts round labels both Voxel models throughout the export", () => {
  const rows = Array.from({ length: 8 }, (_, i) => ({
    text: "Sentence " + i,
    baseline: wav,
    contacts: wav,
  }));
  const json = JSON.stringify(rows);
  assert.deepEqual(readTrials(json, "contacts"), rows);
  assert.throws(() => readTrials(json, "delivery"));
  assert.throws(() => readTrials(JSON.stringify(prompts), "contacts"));
  const round = balance(8, 121, "contacts");
  const votes = round.map(({ A }) => ({
    choice: A === "contacts" ? "A" : "B", plays, transcript: "Sentence",
  }));
  const report = score(rows, round, votes, "contacts");
  assert.equal(report.experiment, "contacts");
  assert.deepEqual(report.totals, { baseline: 0, contacts: 8, tie: 0 });
  for (const model of ["baseline", "contacts"])
    assert.deepEqual(report.transcripts[model], { sentences: 4, words: 8, edits: 4 });
  for (const { A, B, preferred } of report.pairs) {
    assert.deepEqual([A, B].sort(), ["baseline", "contacts"]);
    assert.equal(preferred, "contacts");
  }
  assert.doesNotMatch(JSON.stringify(report), /kokoro|voxel|audio|sentence /i);
  assert.throws(() => score(rows, round, votes, "student"));
  assert.throws(() => score(rows, round, votes, "private"));
});

test("ties and omitted answers stay separate and the download excludes free text", () => {
  const report = score(prompts, order, [
    { choice: "tie", plays, transcript: "   " },
    {
      choice: "A",
      plays: { ...plays, extra: "private" },
      transcript: "private",
      preferred: "voxel",
    },
  ]);
  assert.deepEqual(report.totals, { kokoro: 1, voxel: 0, tie: 1 });
  assert.equal(report.pairs[0].firstListen, null);
  assert.deepEqual(report.transcripts.voxel, { sentences: 0, words: 0, edits: 0 });
  assert.equal(report.transcripts.kokoro.edits, 3);
  assert.doesNotMatch(JSON.stringify(report), /private|audio|home|stars/i);
});

test("incomplete or invalid comparisons cannot be scored", () => {
  const response = { choice: "tie", plays };
  assert.throws(() => score(prompts, order, [response]));
  for (const invalid of [
    { choice: "kokoro" },
    { plays: { A: 2, B: 0 } },
    { plays: { A: 1.5, B: 1 } },
    { transcript: 8 },
    { transcript: "x".repeat(501) },
  ])
    assert.throws(() => score(prompts, order, [response, { ...response, ...invalid }]));
  for (const wrong of [
    [order[0], order[0]],
    [order[0], { ...order[1], B: "kokoro" }],
  ])
    assert.throws(() => score(prompts, wrong, [response, response]));
});
