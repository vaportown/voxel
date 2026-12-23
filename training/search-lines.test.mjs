import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary, tokenize } from "../english.mjs";
import { phraseRows } from "./phrases.mjs";

const read = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const groups = read("search-lines");
const screen = phraseRows(groups, "screen");
const develop = phraseRows(groups, "develop");
const fresh = phraseRows(groups, "fresh");
const rows = [...screen, ...develop, ...fresh];
const words = (text) => text.toLowerCase().match(/[a-z]+(?:'[a-z]+)*/g) ?? [];
const earlier = [
  ...["challenge", "confirm", "generalization", "conversation", "extended",
    "contact-lines", "coda-lines", "unseen", "novel"].flatMap(read).map((r) => r.text),
  ...read("corpus").map((r) => r.words.map((w) => w.word).join(" ")),
  ...read("heldout"),
  ...Object.values(read("phrases")).flatMap((part) => Object.values(part).flat()),
];

test("the three stages have distinct targets and one target per phrase", () => {
  const targets = new Set();
  const seen = new Set();
  for (const [part, total, repeat] of [[screen, 12, 3], [develop, 28, 4], [fresh, 48, 4]]) {
    assert.equal(part.length, total);
    for (const target of new Set(part.map((r) => r.target))) {
      assert.ok(!targets.has(target), target);
      targets.add(target);
      assert.equal(part.filter((r) => r.target === target).length, repeat, target);
    }
    for (const { text, target } of part) {
      assert.match(text, /^[A-Z][a-z]*(?: [A-Za-z][a-z]*){3,6}[.?]$/);
      const tokens = words(text);
      assert.equal(tokens.filter((w) => w === target).length, 1, text);
      assert.ok(!seen.has(tokens.join(" ")), text);
      seen.add(tokens.join(" "));
    }
  }
});

// Check common inflections of these one-syllable targets, including doubled
// final consonants (dripping), silent e (coated vs baked), and y (tried).
function family(word) {
  const stem = word.replace(/e$/, "");
  const base = word.replace(/y$/, "i");
  return [word, word + "s", base + "es", base + "ed", stem + "ed", stem + "ing",
    word + "ing", word + word.at(-1) + "ing", word + word.at(-1) + "ed"];
}

test("fresh words and three-word sequences stay separate from prior material", () => {
  const prior = [...earlier, ...[...screen, ...develop].map((r) => r.text)];
  const seen = new Set(prior.flatMap(words));
  for (const target of Object.keys(groups.fresh))
    assert.deepEqual(family(target).filter((word) => seen.has(word)), []);
  const freshWords = new Set(fresh.flatMap((r) => words(r.text)));
  for (const target of [...Object.keys(groups.screen), ...Object.keys(groups.develop)])
    assert.deepEqual(family(target).filter((word) => freshWords.has(word)), []);
  function triples(text) {
    const tokens = words(text);
    return tokens.slice(2).map((_, i) => tokens.slice(i, i + 3).join(" "));
  }
  const used = new Set(prior.flatMap(triples));
  const repeated = [];
  for (const { text } of fresh) {
    for (const key of triples(text)) {
      if (used.has(key)) repeated.push(key);
      used.add(key);
    }
  }
  assert.deepEqual(repeated, []);
});

test("all 88 phrases have dictionary pronunciations", { skip: !process.env.CMUDICT }, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const { text } of rows) {
    for (const word of words(text)) assert.ok(dictionary.has(word), word);
    assert.ok(!tokenize(text, dictionary).some((token) => token.guessed), text);
  }
});
