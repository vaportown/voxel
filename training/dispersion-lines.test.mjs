import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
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
    "unseen", "transfer-words", "clarity-targets", "flow-lines", "cycle-lines"]) collect(read(name));
  for (const { text } of [...phaseGrid("test"), ...phaseGrid("thirds"), ...shapeGrid()]) collect(text);
  for (const name of ["lyric", "lyric-confirm", "lyric-bass", "lyric-range", "lyric-landing"])
    for (const { text } of lyricGrid(name)) collect(text);
  for (const name of ["listening", "bar-lines"]) {
    const { frames, pairs } = read(name);
    for (const group of Object.values(pairs)) {
      for (const [i, pair] of group.entries())
        for (const word of pair) collect(frames[i].replace("_", word));
    }
  }
  const jet = read("jet-lines");
  for (const [i, pair] of jet.pairs.entries())
    for (const carrier of ["try", "type", "write"])
      for (const word of pair) collect(jet.frames[i].replace("@", carrier).replace("_", word));
  if (process.env.PLAN) {
    const drills = JSON.parse(readFileSync(process.env.PLAN)).slice(0, 450);
    assert.equal(drills.length, 450);
    collect(drills);
  }
  return { vocabulary, seen };
}

const panel = read("dispersion-lines");

test("each target and three-word sequence stays separate from earlier prompts and drills", () => {
  const { vocabulary, seen } = prior();
  assert.deepEqual(Object.keys(panel), ["ordinary", "voiced", "aspirated"]);
  const targets = new Set(Object.values(panel).flat().map(row => row.target));
  assert.equal(targets.size, 48);
  for (const target of targets) {
    assert.match(target, /^[a-z]+$/);
    const forms = ["", "s", "es", "d", "ed", "ing", "er", "ers", "ly", "y"].map(s => target + s);
    for (const suffix of ["ed", "ing"]) forms.push(target + target.at(-1) + suffix);
    if (target.endsWith("e")) forms.push(target.slice(0, -1) + "ing");
    if (target.endsWith("y")) forms.push(target.slice(0, -1) + "ies");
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

test("CMUdict and teacher inputs use matched stressed stops in both voicing groups",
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
        const score = plan(line);
        const index = teacher.tokens.findIndex(t => t.word === target && t.stress === 1);
        assert.ok(index >= 0, target);
        const contact = score.phones.filter(p => p.group === score.notes[index].group);
        // The phase treatment trims 15 ms from each edge of a speech vowel.
        assert.ok(contact.some(p => p.group.speech && p.symbol in vowel && p.symbol !== "ɜ" &&
          !p.nasal && p.end - p.start >= .06), target);
        if (group !== "ordinary") {
          // A preceding /s/ can suppress aspiration even for stressed stops.
          // Verify the actual release in the sentence, including word joins.
          assert.equal(contact[0].symbol, contact[1].symbol, target);
          assert.ok(contact[1].burst && !contact[1].damped, target);
          assert.equal(contact[1].aspirated, group === "aspirated", target);
          assert.equal(contact[0].voice > 0, group === "voiced", target);
        }
      }
    }
    // The two sets match stop place, primary vowel, syllable count, target
    // position, sentence length and punctuation. Surrounding words differ.
    const voiceless = { B: "P", D: "T", G: "K" };
    const counts = { B: 0, D: 0, G: 0 };
    let short = 0;
    const syllables = phones => phones.filter(p => /[012]$/.test(p)).length;
    for (const [i, row] of panel.voiced.entries()) {
      const other = panel.aspirated[i];
      const a = dictionary.get(row.target), b = dictionary.get(other.target);
      assert.ok(Object.hasOwn(voiceless, a[0]));
      assert.equal(b[0], voiceless[a[0]]);
      counts[a[0]]++;
      assert.match(a[1], /1$/);
      assert.equal(a[1], b[1]);
      assert.equal(syllables(a), syllables(b));
      assert.ok([1, 2].includes(syllables(a)));
      short += Number(syllables(a) === 1);
      const x = words(row.text), y = words(other.text);
      assert.equal(x.indexOf(row.target), y.indexOf(other.target));
      assert.equal(x.length, y.length);
      assert.equal(row.text.at(-1), other.text.at(-1));
    }
    assert.deepEqual(counts, { B: 6, D: 5, G: 5 });
    assert.equal(short, 8);
  });
