import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { speech } from "../speech.mjs";
import { challenge } from "../training/challenge.mjs";

const raw = JSON.parse(
  readFileSync(new URL("../training/challenge.json", import.meta.url)),
);

test("the benchmark preserves row order and dictionary pronunciations", () => {
  const rows = challenge();
  assert.deepEqual(rows, raw);
  for (const [split, count, words, questions] of [
    ["validation", 12, 87, 5],
    ["test", 32, 235, 14],
  ]) {
    const group = rows.filter((row) => row.split === split);
    assert.equal(group.length, count);
    assert.equal(group.flatMap((row) => row.text.split(" ")).length, words);
    assert.equal(
      group.filter((row) => row.text.endsWith("?")).length,
      questions,
    );
    for (const { text } of group) assert.deepEqual(speech(text).guesses, []);
  }
});

test("shared triples with earlier corpora or the other split fail validation", () => {
  for (const text of [
    "I see you every weekend.",
    "Pass me the fresh bread.",
    "The kettle keeps going today.",
    "The moon looks different tonight.",
    "The orange umbrella was wet.",
    "The elevator goes to the kitchen.",
  ]) {
    const rows = structuredClone(raw);
    rows.at(-1).text = text;
    assert.throws(() => challenge(rows), /Repeated three-word/, text);
  }
});

test("reject incomplete splits, invalid lengths, and unknown words", () => {
  assert.throws(() => challenge(raw.slice(1)), /12 validation/);
  assert.throws(() => challenge([...raw].reverse()), /validation rows first/);
  const rows = structuredClone(raw);
  rows[0].text = "Too short.";
  assert.throws(() => challenge(rows), /five to ten/);
  rows[0].text = "The zorple is very nice.";
  assert.throws(() => challenge(rows), /dictionary/);
});
