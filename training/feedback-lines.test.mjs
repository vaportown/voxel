import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname } from "node:path";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { nuclei } from "./labial.mjs";
import { trainingRows } from "./labial-cache.mjs";
import { drills as labialDrills } from "./labial-data.mjs";
import { prepare } from "./phones.mjs";
import { history, read, triples, words } from "./place-history.mjs";
import { drills as waveDrills } from "./stop-wave-data.mjs";
import { drills as votDrills } from "./vot-fit.mjs";
import { onsets } from "./feedback.mjs";

const panel = read("feedback-lines"), rows = Object.values(panel).flat();
const targets = new Set(rows.map(r => r.target));
const { sentences, sequences } = history();
const prior = new Set([...sentences].flatMap(words));
function reserve(text) {
  const tokens = words(text);
  for (const word of tokens) prior.add(word);
  for (const triple of triples(tokens)) sequences.add(triple);
}
for (const file of ["place-lines", "replicate-lines", "labial-lines", "stop-wave-lines", "vot-lines"])
  for (const { text } of Object.values(read(file)).flat()) reserve(text);
for (const file of ["place-pairs", "labial-pairs", "stop-wave-pairs"]) {
  const { frames, pairs } = read(file);
  for (const group of Object.values(pairs))
    for (const [i, pair] of group.entries())
      for (const word of pair) reserve(frames[i].replace("_", word));
}
for (const word of ["tip", "tick"]) reserve("Did she leave a " + word + " this time?");
for (const word of ["palm", "calm"]) reserve("Should I water that " + word + " every morning?");

for (const { text } of read("vot-later")) reserve(text);
for (const { frame, words } of read("vot-choices"))
  for (const word of words) reserve(frame.replace("_", word));

const quartets = read("feedback-train");
const alternatives = new Set(quartets.flatMap(r => r.words));
for (const { frame, words: group } of quartets)
  for (const carrier of [frame, "Now we say _.", "Who heard _ here?"])
    for (const word of group) reserve(carrier.replace("_", word));

test("48 fresh targets match sentence position and punctuation without repeating three-word phrases", () => {
  assert.deepEqual(Object.keys(panel), ["p", "control"]);
  assert.equal(targets.size, 48);
  for (const [group, items] of Object.entries(panel)) {
    const n = group === "p" ? 8 : 4;
    assert.equal(items.length, 4 * n);
    for (const [i, { target, text }] of items.entries()) {
      assert.match(text, /^[A-Z][a-z]*(?: [a-z]+){4,8}[.?]$/);
      assert.match(target, /^[a-z]+$/);
      assert.equal(target.startsWith("p"), group === "p");
      assert.ok(!prior.has(target), target);
      const tokens = words(text);
      assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
      assert.ok(tokens.every(w => !alternatives.has(w)), text);
      assert.equal(tokens[0] === target, i < n);
      assert.equal(tokens.at(-1) === target, i >= 3 * n);
      assert.equal(text.endsWith("?"), i % (2 * n) >= n);
      for (const triple of triples(tokens)) {
        assert.ok(!sequences.has(triple), triple);
        sequences.add(triple);
      }
    }
  }
});

// Raw IPA drills have no dictionary spelling. Compare complete words in both encodings.
function pronunciations(row) {
  const { tokens, input } = prepare(row);
  const planned = [];
  for (const token of tokens) {
    if (!token.continuation) planned.push("");
    planned[planned.length - 1] += token.ipa.replace(/[ˈˌ]/gu, "");
  }
  return [...planned, ...input.slice(0, -1).split(" ")];
}

test("target pronunciations exclude earlier panels, training words, and drill phones", {
  skip: !process.env.CMUDICT || !process.env.PLAN,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const arpa = w => dictionary.get(w)?.join(" ");
  const known = new Set([...prior].map(arpa));
  const wordPhones = w => pronunciations({ text: w + ".", lexicon: [[w, dictionary.get(w)]] });
  const cache = trainingRows(dirname(process.env.CMUDICT));
  const training = new Set([...cache, ...labialDrills(), ...waveDrills(), ...votDrills()].flatMap(pronunciations));
  for (const word of alternatives) for (const phone of wordPhones(word)) training.add(phone);
  for (const target of targets) {
    assert.ok(!known.has(arpa(target)), target);
    known.add(arpa(target));
    assert.ok(wordPhones(target).every(s => !training.has(s)), target);
  }
});

test("one stressed /p/ per treatment covers all 15 vowels, with matching control contexts", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const counts = { P: 0, T: 0, K: 0, G: 0 }, vowels = [];
  for (const [group, items] of Object.entries(panel)) {
    const contexts = { initial: 0, vowel: 0, consonant: 0 };
    for (const { text, target } of items) {
      const [stop, stressed] = dictionary.get(target);
      assert.ok(group === "p" ? stop === "P" : ["T", "K", "G"].includes(stop));
      assert.match(stressed, /1$/);
      counts[stop]++;
      const lexicon = [...new Set(words(text))].map(w => [w, dictionary.get(w)]);
      const { line, guesses } = speech(text, { dictionary });
      assert.deepEqual(guesses, [], text);
      const teacher = prepare({ text, split: "probe", lexicon });
      assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
      assert.equal(teacher.input.match(/p/g)?.length ?? 0, Number(group === "p"), text);
      const index = teacher.tokens.findIndex(t => t.word === target);
      assert.equal(teacher.tokens[index].stress, 1, target);
      const score = plan(line), syllable = score.notes[index].group;
      const expected = group === "p" ? [syllable.start] : [];
      assert.deepEqual(onsets(score).map(e => e.vowelStart), expected, text);
      const j = score.phones.findIndex(p => p.group === syllable && p.burst);
      assert.equal(score.phones[j].aspirated, stop !== "G", text);
      const before = score.phones[j - 2];
      contexts[!before ? "initial" : before.symbol in vowel ? "vowel" : "consonant"]++;
      if (group === "p") vowels.push(syllable.nucleus);
    }
    const n = items.length / 8;
    assert.deepEqual(contexts, { initial: 2 * n, vowel: 3 * n, consonant: 3 * n });
  }
  assert.deepEqual(counts, { P: 32, T: 6, K: 5, G: 5 });
  for (const v of nuclei) assert.ok([2, 3].includes(vowels.filter(x => x === v).length), v);
});
