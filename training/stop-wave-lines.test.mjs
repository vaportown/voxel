import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { nuclei } from "./labial.mjs";
import { prepare } from "./phones.mjs";
import { history, read, triples, words } from "./place-history.mjs";
import { stops } from "./stop-wave.mjs";

const panel = read("stop-wave-lines");
const { sentences, sequences } = history();
const prior = new Set([...sentences].flatMap(words));
function reserve(text) {
  const tokens = words(text);
  for (const word of tokens) prior.add(word);
  for (const triple of triples(tokens)) sequences.add(triple);
}
for (const file of ["place-lines", "replicate-lines", "labial-lines"])
  for (const { text } of Object.values(read(file)).flat()) reserve(text);
for (const file of ["place-pairs", "labial-pairs"]) {
  const { frames, pairs } = read(file);
  for (const group of Object.values(pairs))
    for (const [i, pair] of group.entries())
      for (const word of pair) reserve(frames[i].replace("_", word));
}
for (const word of ["tip", "tick"]) reserve("Did she leave a " + word + " this time?");
for (const word of ["palm", "calm"]) reserve("Should I water that " + word + " every morning?");

test("48 new words and no repeated three-word sequences across panels or drills", () => {
  assert.deepEqual(Object.keys(panel), ["onset", "coda", "control"]);
  const targets = new Set(Object.values(panel).flat().map(r => r.target));
  assert.equal(targets.size, 48);
  for (const rows of Object.values(panel)) {
    assert.equal(rows.length, 16);
    for (const [i, { text, target }] of rows.entries()) {
      assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]$/);
      assert.ok(!prior.has(target), target);
      const tokens = words(text);
      assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
      // Match each stop's position and punctuation across both edges and controls.
      assert.equal(tokens[0] === target, i < 4, target);
      assert.equal(tokens.at(-1) === target, i >= 12, target);
      assert.equal(text.endsWith("?"), i % 8 >= 4, target);
      for (const triple of triples(tokens)) {
        assert.ok(!sequences.has(triple), triple);
        sequences.add(triple);
      }
    }
  }
});

test("teacher and Voxel isolate one stressed stop per trial and none in controls", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const known = new Set([...prior].map(w => dictionary.get(w)?.join(" ")));
  const covered = new Set();
  for (const [group, rows] of Object.entries(panel)) {
    const contexts = { vowel: 0, consonant: 0, boundary: 0 };
    for (const [i, { text, target }] of rows.entries()) {
      const lexicon = [...new Set(words(text))].map(word => {
        assert.ok(dictionary.has(word), word);
        return [word, dictionary.get(word)];
      });
      const arpabet = dictionary.get(target);
      assert.ok(!known.has(arpabet.join(" ")), target);
      const { line, guesses } = speech(text, { dictionary });
      assert.deepEqual(guesses, [], text);
      const teacher = prepare({ text, split: "probe", lexicon });
      assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
      const score = plan(line);
      const expected = group === "control" ? [] : ["pbtk"[i % 4]];
      assert.deepEqual(teacher.input.match(/[pbtk]/g) ?? [], expected, text);
      const events = stops(score);
      assert.deepEqual(events.map(e => [e.stop, e.side]), expected.map(s => [s, group]), text);
      const releases = score.phones.filter(p => p.burst && "pbtk".includes(p.symbol));
      assert.deepEqual(releases.map(p => p.symbol), expected, text);
      if (!events.length) continue;
      const onset = group === "onset";
      assert.equal(arpabet.at(onset ? 0 : -1), expected[0].toUpperCase(), target);
      assert.match(arpabet.at(onset ? 1 : -2), /1$/, target);
      const index = teacher.tokens.findIndex(t => t.word === target);
      assert.equal(teacher.tokens[index].stress, 1, target);
      assert.equal(releases[0].group, score.notes[index].group, target);
      covered.add(events[0].nucleus);
      const j = score.phones.indexOf(releases[0]);
      const neighbor = score.phones[onset ? j - 2 : j + 1];
      contexts[!neighbor ? "boundary" : neighbor.symbol in vowel ? "vowel" : "consonant"]++;
    }
    if (group !== "control")
      assert.deepEqual(contexts, { vowel: 6, consonant: 6, boundary: 4 });
  }
  assert.deepEqual(covered, new Set(nuclei));
});
