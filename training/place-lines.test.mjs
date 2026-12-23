import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { history, read, triples, words } from "./place-history.mjs";

const panel = read("place-lines");
const position = ({ text, target }) => {
  const tokens = words(text);
  return tokens[0] === target ? 0 : tokens.at(-1) === target ? 2 : 1;
};

test("48 distinct targets and no three-word repeats from earlier panels or drills", () => {
  const { sequences } = history();
  assert.deepEqual(Object.keys(panel), ["onset", "coda", "control"]);
  const targets = new Set(Object.values(panel).flat().map(row => row.target));
  assert.equal(targets.size, 48);
  for (const rows of Object.values(panel)) {
    assert.equal(rows.length, 16);
    assert.equal(rows.filter(r => r.text.endsWith("?")).length, 8);
    assert.deepEqual([0, 1, 2].map(j => rows.filter(r => position(r) === j).length), [4, 8, 4]);
    for (const { text, target } of rows) {
      assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]$/);
      assert.match(target, /^[a-z]+$/);
      const tokens = words(text);
      assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
      assert.ok(!tokens.some(w => ["tip", "tick", "palm", "calm"].includes(w)), text);
      for (const triple of triples(tokens)) {
        assert.ok(!sequences.has(triple), triple);
        sequences.add(triple);
      }
    }
  }
});

test("each stop has a matching vowel, one release, and an isolated word boundary", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const [group, rows] of Object.entries(panel)) {
    for (const [i, row] of rows.entries()) {
      const { text, target } = row;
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
      const { phones, notes } = plan(line);
      const stops = phones.filter(p => p.symbol === "p" || p.symbol === "k");
      const symbol = i % 2 ? "k" : "p";
      const expected = group === "control" ? [] : [symbol];
      assert.deepEqual(teacher.input.match(/[pk]/g) ?? [], expected, text);
      assert.deepEqual(stops.map(p => p.symbol), expected.concat(expected), text);
      if (group === "control") continue;

      // Adjacent rows match the stressed vowel, sentence position, and punctuation.
      const onset = group === "onset", other = rows[i ^ 1];
      const arpabet = dictionary.get(target);
      assert.equal(arpabet.at(onset ? 0 : -1), symbol.toUpperCase(), target);
      const stress = arpabet.at(onset ? 1 : -2);
      assert.deepEqual(arpabet.filter(p => /[012]$/.test(p)), [stress]);
      assert.match(stress, /1$/);
      assert.equal(stress, dictionary.get(other.target).at(onset ? 1 : -2));
      assert.equal(position(row), position(other));
      assert.equal(text.at(-1), other.text.at(-1));

      const index = teacher.tokens.findIndex(t => t.word === target);
      assert.equal(teacher.tokens[index].stress, 1, target);
      const contact = phones.filter(p => p.group === notes[index].group);
      assert.ok(!contact.some(p => p.symbol === "ɾ"), target);
      const [closure, release] = stops;
      assert.equal(contact.at(onset ? 0 : -2), closure, target);
      assert.equal(contact.at(onset ? 1 : -1), release, target);
      assert.ok(!closure.burst && closure.linked && release.burst, target);
      assert.ok(contact.at(onset ? 2 : -3).symbol in vowel, target);
      const j = phones.indexOf(closure);
      const neighbor = phones[onset ? j - 1 : j + 2];
      if (neighbor) {
        assert.notEqual(neighbor.group, closure.group);
        assert.ok(neighbor.symbol in vowel, text);
        assert.ok(onset ? neighbor.linked : release.linked, text);
        assert.ok(Math.abs(onset ? neighbor.end - closure.start : release.end - neighbor.start) < 1e-7);
      } else assert.equal(position(row), onset ? 0 : 2);
      if (onset) assert.ok(release.aspirated && !release.damped, target);
    }
  }
});
