import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";

const read = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const { ordinary, difficult } = read("phase-lines");
const lines = [...ordinary, ...difficult];
const words = (text) => text.toLowerCase().match(/[a-z]+/g) ?? [];

test("both sets contain 24 new sentences of five to nine words", () => {
  const earlier = [
    ...["challenge", "confirm", "generalization", "conversation", "extended",
      "contact-lines", "coda-lines", "unseen", "novel", "practice"]
      .flatMap(read).map((r) => r.text),
    ...read("corpus").map((r) => r.words.map((w) => w.word).join(" ")),
    ...read("heldout"), ...read("lab-lyrics"), ...Object.values(read("lab-lines")).flat(),
    ...["phrases", "search-lines"].flatMap((name) =>
      Object.values(read(name)).flatMap((split) => Object.values(split).flat())),
  ];
  const key = (text) => words(text).join(" ");
  const seen = new Set(earlier.map(key));
  for (const group of [ordinary, difficult]) {
    assert.equal(group.length, 24);
    assert.ok(group.some((text) => text.endsWith("?")));
    assert.ok(group.some((text) => text.endsWith(".")));
    for (const text of group) {
      assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]$/);
      assert.ok(!seen.has(key(text)), text);
      seen.add(key(text));
    }
  }
});

const transitions = [
  "split", "squeeze", "trucks", "thread", "spring", "drill", "twist", "stripes",
  "clasp", "bridge", "shelves", "masks", "slipped", "crept", "months", "charged",
  "glimpse", "gloves", "width", "twelfth", "crusts", "dusk", "drums", "crunch",
];

test("each difficult word occurs once with eight in each sentence position", () => {
  assert.equal(new Set(transitions).size, 24);
  for (const [i, text] of difficult.entries()) {
    const tokens = words(text);
    assert.deepEqual(tokens.filter((w) => transitions.includes(w)), [transitions[i]]);
    const j = tokens.indexOf(transitions[i]);
    assert.equal(j === 0 ? 0 : j === tokens.length - 1 ? 2 : 1, Math.floor(i / 8));
  }
});

test("speech and the Kokoro input share dictionary syllables", { skip: !process.env.CMUDICT }, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const text of lines) {
    const lexicon = [...new Set(words(text))].map((word) => {
      assert.ok(dictionary.has(word), word);
      return [word, dictionary.get(word)];
    });
    const { line, guesses } = speech(text, { dictionary });
    assert.deepEqual(guesses, [], text);
    const { input, tokens } = prepare({ text, split: "probe", lexicon });
    assert.deepEqual(tokens.map((t) => t.ipa), line.map((note) => note[2]), text);
    assert.equal(input.split(" ").length, words(text).length, text);
    assert.ok(input.endsWith(text.at(-1)) && input.length <= 510, text);
  }
});
