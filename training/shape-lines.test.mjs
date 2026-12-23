import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { grid } from "./phase-song.mjs";

const read = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const { ordinary, difficult } = read("shape-lines");
const lines = [...ordinary, ...difficult];
const words = text => text.toLowerCase().match(/[a-z]+/g) ?? [];
const triples = tokens => tokens.slice(2).map((_, i) => tokens.slice(i, i + 3).join(" "));
const release = ["seeped", "typed", "hopped", "mopped", "popped", "swooped", "napped", "clapped"];
const onset = ["slide", "slugs", "sled", "slang", "slick", "slate", "slope", "sling"];
const others = ["crisp", "gasp", "crumbs", "raft", "bulbs", "scent", "chunks", "vault"];
const targets = [...release, ...onset, ...others];

test("the confirmation excludes earlier word triples and target families", () => {
  const seen = new Set(), vocabulary = new Set();
  function collect(value) {
    if (typeof value === "string") {
      const tokens = words(value);
      for (const token of tokens) vocabulary.add(token);
      for (const triple of triples(tokens)) seen.add(triple);
    } else if (Array.isArray(value?.words)) {
      collect(value.words.map(w => w.word).join(" "));
    } else if (value && typeof value === "object") Object.values(value).forEach(collect);
  }
  for (const file of ["challenge", "confirm", "generalization", "conversation", "extended",
    "contact-lines", "coda-lines", "unseen", "novel", "practice", "corpus", "heldout",
    "phrases", "search-lines", "lab-lines", "lab-lyrics", "phase-lines"]) collect(read(file));
  for (const split of ["test", "thirds"]) for (const { text } of grid(split)) collect(text);
  const roots = ["seep", "type", "hop", "mop", "pop", "swoop", "nap", "clap", "slug",
    "crumb", "bulb", "chunk"];
  for (const root of [...targets, ...roots])
    for (const suffix of ["", "s", "ed", "ing"])
      assert.ok(!vocabulary.has(root + suffix), root + suffix);

  for (const group of [ordinary, difficult]) {
    assert.equal(group.length, 24);
    for (const text of group) {
      assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]$/);
      const tokens = words(text);
      const hits = tokens.filter(word => targets.includes(word));
      assert.deepEqual(hits, group === difficult ? [targets[group.indexOf(text)]] : []);
      for (const triple of triples(tokens)) assert.ok(!seen.has(triple), triple);
      collect(text);
    }
  }
});

test("CMUdict supplies the intended transitions to Voxel and Kokoro", { skip: !process.env.CMUDICT }, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const text of lines) {
    const lexicon = [...new Set(words(text))].map(word => {
      assert.ok(dictionary.has(word), word);
      return [word, dictionary.get(word)];
    });
    const { line, guesses } = speech(text, { dictionary });
    assert.deepEqual(guesses, [], text);
    const { input, tokens } = prepare({ text, split: "probe", lexicon });
    assert.deepEqual(tokens.map(t => t.ipa), line.map(note => note[2]), text);
    assert.equal(input.split(" ").length, words(text).length);
    assert.ok(input.endsWith(text.at(-1)) && input.length <= 510);
  }
  for (const [i, word] of release.entries()) {
    assert.deepEqual(dictionary.get(word).slice(-2), ["P", "T"]);
    const tokens = words(difficult[i]), at = tokens.indexOf(word);
    assert.ok(at > 0 && at + 1 < tokens.length);
    assert.equal(/[012]$/.test(dictionary.get(tokens[at + 1])[0]), i < 4);
  }
  for (const word of onset) assert.deepEqual(dictionary.get(word).slice(0, 2), ["S", "L"]);
});
