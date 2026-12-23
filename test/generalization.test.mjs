import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { generalization } from "../training/challenge.mjs";
import { prepare } from "../training/phones.mjs";

const raw = JSON.parse(
  readFileSync(new URL("../training/generalization.json", import.meta.url)),
);

test("the generalization set contains 32 held-out dictionary sentences", () => {
  const rows = generalization();
  assert.deepEqual(rows, raw);
  assert.equal(rows.length, 32);
  assert.equal(rows.flatMap(({ text }) => text.split(" ")).length, 209);
  assert.equal(rows.filter(({ text }) => text.endsWith("?")).length, 13);
  for (const row of rows) {
    assert.equal(row.split, "test");
    const length = row.text.split(" ").length;
    assert.ok(length >= 5 && length <= 10);
    const { tokens, mark } = prepare(row);
    assert.equal(mark, row.text.at(-1));
    assert.ok(tokens.every((token) => !token.guessed), row.text);
  }
});

test("reject triples from training, both earlier benchmarks, and this set", () => {
  for (const text of [
    "I see you every weekend.",
    "The elevator goes to the kitchen.",
    "Mother says the pizza is cold.",
    "The dog sneezed in my room.",
    "Our first stop will be here.",
  ]) {
    const rows = structuredClone(raw);
    rows.at(-1).text = text;
    assert.throws(() => generalization(rows), /Repeated three-word/, text);
  }
});

test("generalization rejects missing and misassigned sentences", () => {
  assert.throws(() => generalization(raw.slice(1)), /32 test/);
  const rows = structuredClone(raw);
  rows[0].split = "validation";
  assert.throws(() => generalization(rows), /validation/);
});
