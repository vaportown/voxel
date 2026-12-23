import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { englishCoverage } from "../training/english-coverage.mjs";

const rows = (text) => [{ text, split: "train" }];

test("the reference set contains only the 410 Contacts training lines", () => {
  const { training, phones } = englishCoverage("hi HH AY1");
  assert.equal(training.lines, 410);
  assert.equal(training.syllables, 2659);
  assert.equal(phones.types.atLeast3, 2);
});

test("affricates and diphthongs stay intact and contexts cross only syllable boundaries", () => {
  const report = englishCoverage(
    "x CH AY1 JH AH0\nx(2) CH AY2 JH AH0\ny AH0 CH AY1\nz AH0 AH0",
    rows("/ˈtʃaɪ.dʒə/ /ˈtʃaɪ.dʒə/ /ə/ /ə/."),
  );
  assert.deepEqual(report.training, { lines: 1, words: 4, syllables: 6 });
  assert.deepEqual(report.phones.types, { total: 4, seen: 4, atLeast3: 1 });
  assert.deepEqual(report.phones.occurrences, {
    total: 13,
    seen: 13,
    atLeast3: 5,
  });
  assert.deepEqual(report.diphones.types, { total: 5, seen: 3, atLeast3: 0 });
  assert.deepEqual(report.diphones.occurrences, {
    total: 9,
    seen: 7,
    atLeast3: 0,
  });
  assert.deepEqual(report.triphones.types, { total: 3, seen: 2, atLeast3: 0 });
  assert.equal(report.triphones.occurrences.seen, 4);
});

test("default lookup counts a spelling once and accepts a match to any pronunciation", () => {
  const result = englishCoverage(
    "read R IY1 D\nread(2) R EH1 D\nread(3) R EH2 D\nhi HH IY1\nzzq Z AH0\nshh SH\na. EY1",
    rows("/ɑ/."),
  );
  assert.deepEqual(result.builtIn, {
    eligibleHeadwords: 3,
    withoutGuess: 2,
    matchingAnyVariant: 1,
  });
  assert.equal(result.source.pronunciations, 6);
  assert.equal(result.source.skippedNoVowel, 1);
  assert.equal(result.source.selectable, 5);
  assert.equal(result.plan.milestones.phones.types.at100, null);
  assert.throws(() => englishCoverage("shh SH", rows("/ɑ/.")), /vowels/);
});

test("greedy prefixes count distinct gains once and rescore overlapping words", () => {
  const text =
    "echo B AA1 B AA1 B AA1\npair B AA1 D\ncopy B AA1 D\nother T AA1 K";
  const training = rows("/ɑ/.");
  const { plan } = englishCoverage(text, training);
  assert.deepEqual(plan, englishCoverage(text, training).plan);
  assert.deepEqual(plan.firstWords, ["echo", "other", "pair"]);
  assert.equal(plan.words, 3);
  assert.equal(plan.milestones.triphones.types.at100, 3);
  assert.equal(plan.milestones.triphones.occurrences.seen, 7);
  assert.deepEqual(plan.checkpoints.at(-1), {
    words: 3,
    phones: 5,
    diphones: 5,
    triphones: 4,
  });
  const full = englishCoverage("echo B AA1 B", rows("/bɑb/.")).plan;
  assert.equal(full.words, 0);
  assert.equal(full.milestones.diphones.types.at100, 0);
});

test("unaided exact matches include guesses and count rejected words as misses", () => {
  const text =
    "hi HH AY1\nqaf K AA1 F\nqaf(2) K AE1 F\nqaf(3) K AE2 F\nzat Z IY1 T\nx EH1 K S";
  const { builtIn, unaided } = englishCoverage(text, rows("/ɑ/."));
  assert.deepEqual(builtIn, {
    eligibleHeadwords: 4,
    withoutGuess: 1,
    matchingAnyVariant: 1,
  });
  assert.deepEqual(unaided, {
    eligibleHeadwords: 4,
    guessed: 2,
    rejected: 1,
    guessedMatchingAnyVariant: 1,
    matchingAnyVariant: 2,
    matchRate: 0.5,
  });
  assert.equal(englishCoverage("a. EY1", rows("/ɑ/.")).unaided.matchRate, null);
});

test("random prefixes draw from the full pool and the saved plan keeps all keys", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "voxel-coverage-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const planFile = join(dir, "plan.json");
  const lines = [];
  for (const start of ["B", "D", "G", "T", "S"])
    for (const end of ["P", "T", "K", "M", "N", "F", "S", "Z"])
      lines.push(`word(${lines.length + 2}) ${start} AA1 ${end}`);
  const training = rows("/ɑ/.");
  const text = lines.join("\n");
  const { random, plan } = englishCoverage(text, training, { planFile });
  assert.deepEqual(random, englishCoverage(text, training).random);
  assert.deepEqual(
    random.checkpoints.map((p) => p.words),
    [0, 10, 32, 40],
  );
  assert.deepEqual(
    random.checkpoints.map((p) => p.words),
    plan.checkpoints.map((p) => p.words),
  );
  for (const p of random.checkpoints) assert.equal(p.triphones, p.words);
  for (const point of random.budgets) {
    assert.equal(point.greedy.syllables, point.random.syllables);
    assert.equal(point.greedy.triphones, point.random.triphones);
  }
  const keys = JSON.parse(readFileSync(planFile, "utf8"));
  assert.deepEqual(keys.slice(0, 32), plan.firstWords);
  assert.deepEqual(
    [...keys].sort(),
    lines.map((line) => line.split(" ")[0]).sort(),
  );
  assert.throws(() => englishCoverage("hi HH AY1", training, { planFile }), {
    code: "EEXIST",
  });
  assert.deepEqual(JSON.parse(readFileSync(planFile, "utf8")), keys);

  const padded = lines
    .concat(lines.map((_, i) => `zero(${i + 2}) AA1`))
    .join("\n");
  const baseline = englishCoverage(padded, training);
  assert.deepEqual(baseline.plan.checkpoints, plan.checkpoints);
  assert.ok(baseline.random.checkpoints.at(-1).triphones < 40);
});
