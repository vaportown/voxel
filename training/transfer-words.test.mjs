import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { grid as lyricGrid } from "./lyric.mjs";
import { grid as phaseGrid } from "./phase-song.mjs";
import { grid as shapeGrid } from "./shape-song.mjs";

const read = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const words = text => text.toLowerCase().match(/[a-z]+/g) ?? [];
const triples = tokens => tokens.slice(2).map((_, i) => tokens.slice(i, i + 3).join(" "));

function prior() {
  const vocabulary = new Set(), seen = new Set();
  function collect(value) {
    if (typeof value === "string") {
      const tokens = words(value);
      for (const token of tokens) vocabulary.add(token);
      for (const triple of triples(tokens)) seen.add(triple);
    } else if (Array.isArray(value?.words)) {
      collect(value.words.map(w => w.word).join(" "));
    } else if (value && typeof value === "object") Object.values(value).forEach(collect);
  }
  for (const name of ["challenge", "clarity-panel", "coda-lines", "confirm", "contact-lines",
    "conversation", "corpus", "extended", "generalization", "heldout", "lab-lines", "lab-lyrics",
    "novel", "phase-lines", "phrases", "practice", "search-lines", "shape-holdback", "shape-lines",
    "unseen"]) collect(read(name));
  for (const { text } of [...phaseGrid("test"), ...phaseGrid("thirds"), ...shapeGrid()]) collect(text);
  for (const name of ["lyric", "lyric-confirm", "lyric-bass", "lyric-range", "lyric-landing"])
    for (const { text } of lyricGrid(name)) collect(text);
  if (process.env.PLAN) {
    const drills = JSON.parse(readFileSync(process.env.PLAN)).slice(0, 450);
    assert.equal(drills.length, 450);
    collect(drills);
  }
  return { vocabulary, seen };
}

const panel = read("transfer-words");

test("each target and three-word sequence stays separate from earlier prompts and drills", () => {
  const { vocabulary, seen } = prior();
  assert.deepEqual(Object.keys(panel), ["ordinary", "stops", "polysyllables"]);
  const targets = new Set(Object.values(panel).flat().map(row => row.target));
  assert.equal(targets.size, 48);
  for (const target of targets) {
    assert.match(target, /^[a-z]+$/);
    const forms = ["", "s", "es", "d", "ed", "ing", "er", "ers", "ly", "y"].map(s => target + s);
    for (const suffix of ["ed", "ing"]) forms.push(target + target.at(-1) + suffix);
    if (target.endsWith("e")) forms.push(target.slice(0, -1) + "ing");
    for (const word of forms) assert.ok(!vocabulary.has(word), word);
  }
  for (const rows of Object.values(panel)) {
    assert.equal(rows.length, 16);
    assert.equal(rows.filter(row => row.text.endsWith("?")).length, 8);
    const positions = [0, 0, 0];
    for (const { text, target } of rows) {
      assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]$/);
      const tokens = words(text);
      assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
      positions[tokens[0] === target ? 0 : tokens.at(-1) === target ? 2 : 1]++;
      for (const triple of triples(tokens)) {
        assert.ok(!seen.has(triple), triple);
        seen.add(triple);
      }
    }
    assert.deepEqual(positions, [4, 8, 4]);
  }
});

test("CMUdict matches the teacher input and balances voicing at both ends of stop targets",
  { skip: !process.env.CMUDICT }, () => {
    const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
    for (const [group, rows] of Object.entries(panel)) {
      for (const { text, target } of rows) {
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
        const phones = dictionary.get(target);
        const syllables = phones.filter(phone => /[012]$/.test(phone)).length;
        if (group === "ordinary") assert.ok(syllables <= 2, target);
        if (group === "polysyllables") assert.ok(syllables >= 3, target);
        if (group === "stops") {
          assert.equal(syllables, 1, target);
          assert.match(phones[1], /^[LR]$/, target);
        }
      }
    }
    for (const index of [0, -1]) {
      const edge = panel.stops.map(({ target }) => dictionary.get(target).at(index));
      assert.deepEqual(new Set(edge), new Set(["P", "T", "K", "B", "D", "G"]));
      assert.equal(edge.filter(phone => /^[BDG]$/.test(phone)).length, 8);
    }
  });
