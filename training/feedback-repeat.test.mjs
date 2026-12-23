import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname } from "node:path";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { onsets } from "./feedback.mjs";
import { trainingRows } from "./labial-cache.mjs";
import { drills as labialDrills } from "./labial-data.mjs";
import { prepare } from "./phones.mjs";
import { history, read, triples, words } from "./place-history.mjs";
import { drills as waveDrills } from "./stop-wave-data.mjs";
import { drills as votDrills } from "./vot-fit.mjs";

const rows = read("feedback-repeat");
const targets = new Set(rows.map(r => r.target));
const { sentences, sequences } = history();
const prior = new Set([...sentences].flatMap(words));
function reserve(text) {
  const tokens = words(text);
  for (const word of tokens) prior.add(word);
  for (const triple of triples(tokens)) sequences.add(triple);
}
for (const file of ["place-lines", "replicate-lines", "labial-lines", "stop-wave-lines",
  "vot-lines", "vot-later", "feedback-lines"])
  for (const { text } of Object.values(read(file)).flat()) reserve(text);
for (const file of ["place-pairs", "labial-pairs", "stop-wave-pairs"]) {
  const { frames, pairs } = read(file);
  for (const group of Object.values(pairs))
    for (const [i, pair] of group.entries())
      for (const word of pair) reserve(frames[i].replace("_", word));
}
for (const word of ["tip", "tick"]) reserve("Did she leave a " + word + " this time?");
for (const word of ["palm", "calm"]) reserve("Should I water that " + word + " every morning?");
for (const { frame, words: group } of [...read("vot-choices"), ...read("feedback-train")])
  for (const word of group) reserve(frame.replace("_", word));
for (const { words: group } of read("feedback-train"))
  for (const word of group) for (const f of ["Now we say _.", "Who heard _ here?"]) reserve(f.replace("_", word));

test("32 fresh targets in four rotating carriers and separate conversational sentences", () => {
  assert.equal(rows.length, 32);
  assert.equal(targets.size, rows.length);
  const frames = new Map();
  let first = 0, last = 0;
  for (const { target, neutral, conversation } of rows) {
    assert.match(target, /^p[a-z]+$/);
    assert.ok(!prior.has(target), target);
    assert.match(neutral, /^[A-Z][a-z]*(?: [a-z]+){3}[.?]$/);
    assert.match(conversation, /^[A-Z][a-z]*(?: [a-z]+){4,8}[.?]$/);
    for (const text of [neutral, conversation]) {
      assert.deepEqual(words(text).filter(w => targets.has(w)), [target]);
    }
    const frame = neutral.replace(target, "_");
    frames.set(frame, (frames.get(frame) ?? 0) + 1);
    const tokens = words(conversation);
    first += tokens[0] === target;
    last += tokens.at(-1) === target;
    for (const triple of triples(tokens)) {
      assert.ok(!sequences.has(triple), triple);
      sequences.add(triple);
    }
  }
  assert.deepEqual([...frames.values()], [8, 8, 8, 8]);
  assert.deepEqual([first, last], [8, 8]);
});

// Compare both the planned IPA and the teacher's rendering of each complete word.
function pronunciations(row) {
  const { tokens, input } = prepare(row), planned = [];
  for (const token of tokens) {
    if (!token.continuation) planned.push("");
    planned[planned.length - 1] += token.ipa.replace(/[ˈˌ]/gu, "");
  }
  return [...planned, ...input.slice(0, -1).split(" ")];
}

test("no previously used pronunciation, one stressed aspirated /p/ in each context", {
  skip: !process.env.CMUDICT || !process.env.PLAN,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const training = [...trainingRows(dirname(process.env.CMUDICT)), ...labialDrills(), ...waveDrills(), ...votDrills()];
  const seen = new Set(training.flatMap(pronunciations));
  const phones = word => pronunciations({text: word + ".", lexicon: [[word, dictionary.get(word)]]});
  for (const word of prior) {
    if (dictionary.get(word)?.[0] === "P") for (const ipa of phones(word)) seen.add(ipa);
  }
  const contexts = { initial: 0, vowel: 0, consonant: 0 };
  for (const { target, neutral, conversation } of rows) {
    const [stop, stressed] = dictionary.get(target);
    assert.equal(stop, "P");
    assert.match(stressed, /1$/);
    const forms = phones(target);
    assert.ok(forms.every(s => !seen.has(s)), target);
    for (const s of forms) seen.add(s);
    for (const text of [neutral, conversation]) {
      const lexicon = [...new Set(words(text))].map(w => [w, dictionary.get(w)]);
      const { line, guesses } = speech(text, { dictionary });
      assert.deepEqual(guesses, [], text);
      const teacher = prepare({ text, split: "probe", lexicon });
      assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
      assert.equal(teacher.input.match(/p/g)?.length, 1, text);
      const index = teacher.tokens.findIndex(t => t.word === target);
      assert.equal(teacher.tokens[index].stress, 1);
      const score = plan(line), group = score.notes[index].group;
      assert.deepEqual(onsets(score).map(e => e.vowelStart), [group.start], text);
      if (text === conversation) {
        const j = score.phones.findIndex(p => p.group === group && p.burst);
        const before = score.phones[j - 2];
        contexts[!before ? "initial" : before.symbol in vowel ? "vowel" : "consonant"]++;
      }
    }
  }
  assert.deepEqual(contexts, { initial: 8, vowel: 12, consonant: 12 });
});
