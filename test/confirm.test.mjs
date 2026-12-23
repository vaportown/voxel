import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { confirm } from "../training/challenge.mjs";
import { prepare } from "../training/phones.mjs";

const raw = JSON.parse(
  readFileSync(new URL("../training/confirm.json", import.meta.url)),
);

test("confirmation uses 32 dictionary sentences reserved for testing", () => {
  const rows = confirm();
  assert.deepEqual(rows, raw);
  assert.equal(rows.length, 32);
  assert.equal(rows.flatMap(({ text }) => text.split(" ")).length, 214);
  assert.equal(rows.filter(({ text }) => text.endsWith("?")).length, 14);
  for (const row of rows) {
    assert.equal(row.split, "test");
    const { tokens, mark } = prepare(row);
    assert.equal(mark, row.text.at(-1));
    assert.ok(tokens.every((token) => !token.guessed), row.text);
  }
});

test("confirmation rejects shared triples with prior and current sentences", () => {
  for (const text of [
    "I see you every weekend.",
    "The elevator goes to the kitchen.",
    "Mother says the pizza is cold.",
    "The dog sneezed in my room.",
  ]) {
    const rows = structuredClone(raw);
    rows.at(-1).text = text;
    assert.throws(() => confirm(rows), /Repeated three-word/, text);
  }
});

test("confirmation rejects missing rows and validation data", () => {
  assert.throws(() => confirm(raw.slice(1)), /32 test/);
  const rows = structuredClone(raw);
  rows[0].split = "validation";
  assert.throws(() => confirm(rows), /validation/);
});
