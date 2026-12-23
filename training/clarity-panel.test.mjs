import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { grid as phaseGrid } from "./phase-song.mjs";
import { grid as shapeGrid } from "./shape-song.mjs";

const read = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const panel = read("clarity-panel");
const words = text => text.toLowerCase().match(/[a-z]+/g) ?? [];
const triples = tokens => tokens.slice(2).map((_, i) => tokens.slice(i, i + 3).join(" "));

// Each coda sequence occurs before vowels in rows 0–7 and consonants in rows 8–15.
const targets = read("clarity-targets");
const codas = {
  stops: ["P", "B", "T", "D", "K", "G", "P", "B"],
  fricatives: ["F", "V", "TH", "DH", "S", "Z", "SH", "ZH"],
};

test("three balanced panels hold out sentences, word triples, and 32 target words", () => {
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
  for (const name of ["challenge", "coda-lines", "confirm", "contact-lines", "conversation",
    "corpus", "extended", "generalization", "heldout", "lab-lines", "lab-lyrics", "novel",
    "phase-lines", "phrases", "practice", "search-lines", "shape-holdback", "shape-lines",
    "unseen"]) collect(read(name));
  for (const { text } of [...phaseGrid("test"), ...phaseGrid("thirds"), ...shapeGrid()]) collect(text);

  const all = new Set(Object.values(targets).flat());
  assert.equal(all.size, 32);
  for (const word of all) assert.ok(!vocabulary.has(word), word);
  assert.deepEqual(Object.keys(panel), ["ordinary", "stops", "fricatives"]);
  for (const [group, lines] of Object.entries(panel)) {
    assert.equal(lines.length, 16);
    assert.equal(lines.filter(text => text.endsWith("?")).length, 8);
    for (const [i, text] of lines.entries()) {
      assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]$/);
      const tokens = words(text);
      assert.deepEqual(tokens.filter(w => all.has(w)), targets[group] ? [targets[group][i]] : []);
      for (const triple of triples(tokens)) {
        assert.ok(!seen.has(triple), triple);
        seen.add(triple);
      }
    }
  }
});

test("CMUdict supplies matched speech input and the intended coda transitions",
  { skip: !process.env.CMUDICT }, () => {
    const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
    for (const [group, lines] of Object.entries(panel)) {
      for (const [i, text] of lines.entries()) {
        const tokens = words(text);
        const lexicon = [...new Set(tokens)].map(word => {
          assert.ok(dictionary.has(word), word);
          return [word, dictionary.get(word)];
        });
        const { line, guesses } = speech(text, { dictionary });
        assert.deepEqual(guesses, [], text);
        const teacher = prepare({ text, split: "probe", lexicon });
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(note => note[2]), text);
        assert.equal(teacher.input.split(" ").length, tokens.length);
        assert.ok(teacher.input.endsWith(text.at(-1)) && teacher.input.length <= 510);
        if (!targets[group]) continue;
        const word = targets[group][i], at = tokens.indexOf(word);
        assert.ok(at > 0 && at + 1 < tokens.length, text);
        assert.equal(dictionary.get(word).at(-1), codas[group][i % 8], word);
        assert.equal(/[012]$/.test(dictionary.get(tokens[at + 1])[0]), i < 8, text);
      }
    }
  });
