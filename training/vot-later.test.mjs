import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname } from "node:path";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { trainingRows } from "./labial-cache.mjs";
import { drills as labialDrills } from "./labial-data.mjs";
import { prepare } from "./phones.mjs";
import { history, read, triples, words } from "./place-history.mjs";
import { drills as waveDrills } from "./stop-wave-data.mjs";
import { drills as votDrills } from "./vot-fit.mjs";
import { events } from "./vot.mjs";

const rows = read("vot-later");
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

for (const { frame, words } of read("vot-choices"))
  for (const word of words) reserve(frame.replace("_", word));

test("24 fresh targets in balanced sentences without repeated three-word phrases", () => {
  assert.equal(rows.length, 24);
  assert.equal(targets.size, 24);
  assert.equal(rows.filter(r => r.text.endsWith("?")).length, 12);
  for (const { text, target } of rows) {
    assert.match(text, /^[A-Z][a-z]*(?: [a-z]+){4,8}[.?]$/);
    assert.ok(!prior.has(target), target);
    const tokens = words(text);
    assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
    for (const triple of triples(tokens)) {
      assert.ok(!sequences.has(triple), triple);
      sequences.add(triple);
    }
  }
});

// Include IPA-only training words that never appear in the spelling lists.
function pronunciations(row) {
  const { tokens, input } = prepare(row);
  const planned = [];
  for (const token of tokens) {
    if (!token.continuation) planned.push("");
    planned[planned.length - 1] += token.ipa.replace(/[ˈˌ]/gu, "");
  }
  return { planned, teacher: input.slice(0, -1).split(" ") };
}

test("one stressed aspirated /p/ per sentence, no earlier target pronunciations", {
  skip: !process.env.CMUDICT || !process.env.PLAN,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const known = new Set([...prior].map(w => dictionary.get(w)?.join(" ")));
  const training = [...trainingRows(dirname(process.env.CMUDICT)), ...labialDrills(),
    ...waveDrills(), ...votDrills()].map(pronunciations);
  const contexts = { initial: 0, vowel: 0, consonant: 0 };
  for (const { text, target } of rows) {
    const phones = dictionary.get(target);
    assert.equal(phones[0], "P");
    assert.match(phones[1], /1$/);
    assert.ok(!known.has(phones.join(" ")), target);
    known.add(phones.join(" "));
    const probe = pronunciations({ text: target + ".", lexicon: [[target, phones]] });
    for (const key of ["planned", "teacher"])
      assert.ok(!training.some(row => row[key].includes(probe[key][0])), target);
    const lexicon = [...new Set(words(text))].map(w => [w, dictionary.get(w)]);
    const { line, guesses } = speech(text, { dictionary });
    assert.deepEqual(guesses, [], text);
    const teacher = prepare({ text, split: "probe", lexicon });
    assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
    const score = plan(line), found = events(score);
    assert.deepEqual(found.map(e => e.stop), ["p"], text);
    const index = teacher.tokens.findIndex(t => t.word === target);
    assert.equal(teacher.tokens[index].stress, 1);
    const j = score.phones.findIndex(p => p.burst && p.start === found[0].release);
    assert.ok(score.phones[j].aspirated && score.phones[j].group === score.notes[index].group, text);
    const before = score.phones[j - 2];
    contexts[!before ? "initial" : before.symbol in vowel ? "vowel" : "consonant"]++;
  }
  assert.ok(contexts.initial >= 6 && contexts.vowel >= 6);
});
