import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";

const read = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const groups = read("lab-lines");
const targets = Object.keys(groups);
const lines = Object.values(groups).flat();
const words = (text) => text.toLowerCase().match(/[a-z]+(?:'[a-z]+)*/g) ?? [];
const prior = [
  ...["challenge", "confirm", "generalization", "conversation", "extended",
    "contact-lines", "coda-lines", "unseen", "novel"].flatMap(read).map((r) => r.text),
  ...read("corpus").map((r) => r.words.map((w) => w.word).join(" ")),
  ...read("heldout"), ...read("lab-lyrics"),
  ...["phrases", "search-lines"].flatMap((name) =>
    Object.values(read(name)).flatMap((split) => Object.values(split).flat())),
];

test("each new target has four distinct phrases spanning three positions", () => {
  assert.equal(targets.length, 12);
  assert.equal(lines.length, 48);
  for (const [target, texts] of Object.entries(groups)) {
    assert.match(target, /^[a-z]+$/);
    assert.equal(texts.length, 4, target);
    const positions = new Set();
    for (const text of texts) {
      assert.match(text, /^[A-Z][a-z]*(?: [A-Za-z][a-z]*){3,6}[.?]$/);
      const tokens = words(text);
      assert.deepEqual(tokens.filter((w) => targets.includes(w)), [target], text);
      const i = tokens.indexOf(target);
      positions.add(i === 0 ? "start" : i === tokens.length - 1 ? "end" : "middle");
    }
    assert.equal(positions.size, 3, target);
  }
});

function checkTargets(lines) {
  const used = new Set(lines.flatMap(words).map((w) => w.replace(/'s$/, "")));
  for (const target of targets) {
    // Include plurals, common derivations and doubled consonants as in "slipping".
    const family = ["", "s", "es", "ed", "ing", "er", "ers", "y", "ly", "ier", "iest"]
      .map((suffix) => target + suffix);
    for (const suffix of ["ed", "ing", "er", "ers"])
      family.push(target + target.at(-1) + suffix);
    assert.deepEqual(family.filter((word) => used.has(word)), [], target);
  }
}

test("targets and three-word sequences stay separate from earlier material", () => {
  checkTargets(prior);
  function triples(text) {
    const w = words(text);
    return w.slice(2).map((_, i) => w.slice(i, i + 3).join(" "));
  }
  const seen = new Set(prior.flatMap(triples));
  for (const text of lines) {
    for (const triple of triples(text)) {
      assert.ok(!seen.has(triple), triple);
      seen.add(triple);
    }
  }
});

test("targets stay out of the first 450 pronunciation keys", { skip: !process.env.PLAN }, () => {
  const keys = JSON.parse(readFileSync(process.env.PLAN, "utf8")).slice(0, 450);
  assert.equal(keys.length, 450);
  checkTargets(keys);
});

test("speech and teacher use the same dictionary syllables", { skip: !process.env.CMUDICT }, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const text of lines) {
    const { line, guesses } = speech(text, { dictionary });
    assert.deepEqual(guesses, [], text);
    const lexicon = [...new Set(words(text))].map((word) => {
      assert.ok(dictionary.has(word), word);
      return [word, dictionary.get(word)];
    });
    const { input, tokens } = prepare({ text, lexicon, split: "probe" });
    assert.deepEqual(tokens.map((t) => t.ipa), line.map((note) => note[2]), text);
    assert.ok(input.endsWith(text.at(-1)) && input.length <= 510, text);
    assert.equal(input.split(" ").length, words(text).length, text);
  }
});
