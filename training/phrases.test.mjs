import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { phraseRows } from "./phrases.mjs";

const read = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const groups = read("phrases");
const train = phraseRows(groups, "train");
const probe = phraseRows(groups, "probe");
const words = (text) => text.slice(0, -1).toLowerCase().split(" ");

test("each target occurs once per phrase and in all three positions", () => {
  const seen = new Set();
  for (const [rows, count, repeats] of [[train, 21, 8], [probe, 6, 4]]) {
    assert.equal(rows.length, count * repeats);
    const targets = new Set(rows.map((row) => row.target));
    assert.equal(targets.size, count);
    for (const target of targets) {
      const phrases = rows.filter((row) => row.target === target);
      assert.equal(phrases.length, repeats, target);
      const positions = new Set();
      for (const { text } of phrases) {
        assert.match(text, /^[A-Z][a-z]*(?: [A-Za-z][a-z]*){3,6}[.?]$/);
        const tokens = words(text);
        assert.ok(!seen.has(tokens.join(" ")), text);
        seen.add(tokens.join(" "));
        assert.equal(tokens.filter((word) => word === target).length, 1, text);
        const i = tokens.indexOf(target);
        positions.add(i === 0 ? "start" : i === tokens.length - 1 ? "end" : "middle");
      }
      assert.equal(positions.size, 3, target);
    }
  }
});

test("phrase probe targets stay out of new and earlier training text", () => {
  const held = new Set(Object.keys(groups.probe));
  const prior = ["conversation", "extended", "contact-lines", "corpus"]
    .flatMap(read)
    .filter((row) => row.split !== "test");
  for (const row of [...train, ...prior]) {
    const text = row.text ?? row.words.map((part) => part.word).join(" ");
    for (const word of text.toLowerCase().match(/[a-z]+(?:'[a-z]+)*/g))
      assert.ok(!held.has(word), text);
  }
});

test("training phrases share no triples with the four evaluation sets", () => {
  const reserved = [
    ...["challenge", "confirm", "generalization"].flatMap(read).filter((r) => r.split === "test"),
    ...read("coda-lines").filter((r) => r.split === "probe"),
    ...read("heldout").map((text) => ({ text })),
    ...probe,
  ];
  function triples({ text }) {
    const tokens = words(text.replaceAll("-", " "));
    return tokens.slice(2).map((_, i) => tokens.slice(i, i + 3).join(" "));
  }
  const seen = new Set(reserved.flatMap(triples));
  assert.deepEqual(train.flatMap(triples).filter((key) => seen.has(key)), []);
});
