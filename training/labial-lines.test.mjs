import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { transitions } from "./labial.mjs";
import { history, read, triples, words } from "./place-history.mjs";

const panel = read("labial-lines");

test("labial targets exclude earlier vocabulary and prompts avoid repeated three-word sequences", () => {
  // Includes sentence and phrase training plus all 450 drill words when PLAN is set.
  // The other 98 teacher drills are generated IPA sequences without lexical targets.
  const { sentences, sequences } = history();
  const vocabulary = new Set([...sentences].flatMap(words));
  function reserve(text) {
    const tokens = words(text);
    for (const word of tokens) vocabulary.add(word);
    for (const triple of triples(tokens)) sequences.add(triple);
  }
  for (const file of ["place-lines", "replicate-lines"])
    for (const { text } of Object.values(read(file)).flat()) reserve(text);
  const { frames, pairs } = read("place-pairs");
  for (const group of Object.values(pairs))
    for (const [i, pair] of group.entries())
      for (const target of pair) reserve(frames[i].replace("_", target));
  for (const word of ["tip", "tick"]) reserve("Did she leave a " + word + " this time?");
  for (const word of ["palm", "calm"]) reserve("Should I water that " + word + " every morning?");

  assert.deepEqual(Object.keys(panel), ["onset", "coda", "control"]);
  const targets = new Set(Object.values(panel).flat().map(r => r.target));
  assert.equal(targets.size, 48);
  for (const rows of Object.values(panel)) {
    assert.equal(rows.length, 16);
    assert.equal(rows.filter(r => r.text.endsWith("?")).length, 8);
    const positions = [0, 0, 0];
    for (const { target, text } of rows) {
      assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]$/);
      assert.ok(!vocabulary.has(target), target);
      const tokens = words(text);
      assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
      positions[tokens[0] === target ? 0 : tokens.at(-1) === target ? 2 : 1]++;
      for (const triple of triples(tokens)) {
        assert.ok(!sequences.has(triple), triple);
        sequences.add(triple);
      }
    }
    assert.deepEqual(positions, [4, 8, 4]);
  }
});

test("teacher and Voxel agree on stressed labial contacts, following contexts, and controls", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const contexts = { vowel: 0, consonant: 0, final: 0 }, controls = { B: 0, T: 0, K: 0 };
  for (const [group, rows] of Object.entries(panel)) {
    const vowels = new Set();
    for (const { text, target } of rows) {
      const tokens = words(text);
      const lexicon = [...new Set(tokens)].map(word => {
        assert.ok(dictionary.has(word), word);
        return [word, dictionary.get(word)];
      });
      const { line, guesses } = speech(text, { dictionary });
      assert.deepEqual(guesses, [], text);
      const teacher = prepare({ text, split: "probe", lexicon });
      assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
      assert.equal(teacher.input.split(" ").length, tokens.length);
      assert.ok(teacher.input.endsWith(text.at(-1)) && teacher.input.length <= 510);
      const score = plan(line);
      assert.deepEqual(transitions(score).map(event => event.side), group === "control" ? [] : [group], text);
      const { phones, notes } = score;
      const stops = phones.filter(p => p.symbol === "p");
      const count = group === "control" ? 0 : 1;
      assert.equal(teacher.input.match(/p/g)?.length ?? 0, count, text);
      assert.equal(stops.length, 2 * count, text);
      const arpabet = dictionary.get(target);
      if (!count) {
        controls[arpabet[0]]++;
        continue;
      }

      const onset = group === "onset";
      assert.equal(arpabet.at(onset ? 0 : -1), "P", target);
      const stress = arpabet.at(onset ? 1 : -2);
      assert.match(stress, /1$/, target);
      vowels.add(stress);
      const index = teacher.tokens.findIndex(t => t.word === target);
      assert.equal(teacher.tokens[index].stress, 1, target);
      const contact = phones.filter(p => p.group === notes[index].group);
      const [closure, release] = stops;
      assert.equal(contact.at(onset ? 0 : -2), closure, target);
      assert.equal(contact.at(onset ? 1 : -1), release, target);
      assert.ok(!closure.burst && closure.linked && release.burst, target);
      assert.ok(contact.at(onset ? 2 : -3).symbol in vowel, target);
      if (onset) assert.ok(release.aspirated && !release.damped, target);
      else {
        const after = phones[phones.indexOf(release) + 1];
        assert.equal(release.linked, !!after, target);
        contexts[!after ? "final" : after.symbol in vowel ? "vowel" : "consonant"]++;
      }
    }
    if (group !== "control") assert.equal(vowels.size, group === "onset" ? 14 : 8);
  }
  assert.deepEqual(contexts, { vowel: 6, consonant: 6, final: 4 });
  assert.deepEqual(controls, { B: 6, T: 5, K: 5 });
});
