import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { tokenize } from "../english.mjs";
import { syllable } from "../plan.mjs";

function read(name) {
  const path = new URL(`../training/${name}.json`, import.meta.url);
  return JSON.parse(readFileSync(path, "utf8"));
}

const words = (text) => text.slice(0, -1).toLowerCase().split(" ");
const triples = (row) => row.slice(2).map((_, i) => row.slice(i, i + 3).join(" "));

test("unseen speech has known pronunciations and new three-word sequences", () => {
  const previous = [
    ...read("conversation").map(({ text }) => words(text)),
    ...read("corpus").map(({ words }) => words.map(({ word }) => word)),
  ];
  const seen = new Set(previous.flatMap(triples));
  const rows = read("unseen");
  assert.equal(rows.length, 16);
  let count = 0, characters = 0, syllables = 0, questions = 0;
  for (const { text } of rows) {
    assert.match(text, /^[A-Z][a-z]*(?: [A-Za-z]+){3,7}[.?!]$/);
    const row = words(text);
    for (const triple of triples(row)) {
      assert.ok(!seen.has(triple), triple);
      seen.add(triple);
    }
    const tokens = tokenize(text);
    assert.deepEqual(tokens.pop(), { pause: text.at(-1) });
    assert.deepEqual(tokens.filter(t => !t.continuation).map(t => t.word), row);
    for (const token of tokens) {
      assert.ok(!token.guessed, token.word);
      assert.doesNotThrow(() => syllable(token.ipa));
    }
    count += row.length;
    characters += text.length - 1;
    syllables += tokens.length;
    if (text.endsWith("?")) questions++;
  }
  assert.deepEqual([count, characters, syllables, questions], [90, 472, 126, 6]);
});
