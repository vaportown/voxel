import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { speech } from "../speech.mjs";
import { prepare } from "../training/phones.mjs";

const read = (name) =>
  JSON.parse(
    readFileSync(new URL(`../training/${name}.json`, import.meta.url)),
  );
const normalize = (text) => text.toLowerCase().slice(0, -1);
const triples = (text) => {
  const words = normalize(text).split(" ");
  return words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
};

test("expanded speech training and new evaluation have separate word sequences", () => {
  const prior = read("conversation");
  const unseen = read("unseen");
  const earlier = read("corpus").map(({ words }) => ({
    text: words.map((w) => w.word).join(" ") + ".",
  }));
  const extended = read("extended"),
    novel = read("novel");
  assert.ok(extended.length >= 160 && extended.length <= 192);
  assert.equal(novel.length, 16);
  const all = [...prior, ...unseen, ...earlier];
  const seen = new Set(all.map((row) => normalize(row.text)));
  const held = new Set(
    [...unseen, ...prior.filter((r) => r.split === "test")].flatMap((row) =>
      triples(row.text),
    ),
  );
  const previous = new Set(
    [...all, ...extended].flatMap((row) => triples(row.text)),
  );

  for (const rows of [extended, novel]) {
    const blocked = rows === novel ? previous : held;
    for (const row of rows) {
      const { text } = row;
      assert.match(text, /^[A-Z][A-Za-z']*(?: [A-Za-z']+){2,8}[.!?]$/);
      assert.ok(!seen.has(normalize(text)), text);
      seen.add(normalize(text));
      for (const triple of triples(text))
        assert.ok(!blocked.has(triple), triple);
      const { input, tokens, segments } = prepare(row);
      const { line, guesses } = speech(text);
      assert.equal(input.at(-1), text.at(-1));
      assert.equal(input.split(" ").length, text.split(" ").length);
      assert.deepEqual(guesses, []);
      assert.equal(segments.length, line.length);
      assert.deepEqual(
        tokens.map((t) => t.ipa),
        line.map((note) => note[2]),
      );
    }
  }
});
