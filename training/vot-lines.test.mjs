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

const panel = read("vot-lines"), choices = read("vot-choices");
const lines = Object.values(panel).flat();
const targets = [...lines.map(r => r.target), ...choices.flatMap(r => r.words)];
const { sentences, sequences } = history();
const prior = new Set([...sentences].flatMap(words));
function reserve(text) {
  const tokens = words(text);
  for (const word of tokens) prior.add(word);
  for (const triple of triples(tokens)) sequences.add(triple);
}
for (const file of ["place-lines", "replicate-lines", "labial-lines", "stop-wave-lines"])
  for (const { text } of Object.values(read(file)).flat()) reserve(text);
for (const file of ["place-pairs", "labial-pairs", "stop-wave-pairs"]) {
  const { frames, pairs } = read(file);
  for (const group of Object.values(pairs))
    for (const [i, pair] of group.entries())
      for (const word of pair) reserve(frames[i].replace("_", word));
}
for (const word of ["tip", "tick"]) reserve("Did she leave a " + word + " this time?");
for (const word of ["palm", "calm"]) reserve("Should I water that " + word + " every morning?");

test("48 new sentence targets balance position and intonation without repeating phrases", () => {
  assert.deepEqual(Object.keys(panel), ["p", "t", "k", "control"]);
  assert.equal(new Set(targets).size, 72);
  for (const [group, rows] of Object.entries(panel)) {
    const n = ["p", "control"].includes(group) ? 4 : 2;
    assert.equal(rows.length, 4 * n);
    for (const [i, { text, target }] of rows.entries()) {
      assert.match(text, /^[A-Z][a-z]*(?: [a-z]+){4,8}[.?]$/);
      assert.ok(!prior.has(target), target);
      const tokens = words(text);
      assert.deepEqual(tokens.filter(w => targets.includes(w)), [target]);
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

test("only named diagnostic alternatives reuse earlier vocabulary or cached pronunciations", {
  skip: !process.env.CMUDICT || !process.env.PLAN,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const pronunciation = w => dictionary.get(w)?.join(" ");
  assert.equal(new Set(targets.map(pronunciation)).size, targets.length);
  const rows = trainingRows(dirname(process.env.CMUDICT));
  const cached = new Set(rows.flatMap(r => r.words ?? words(r.text.replace(/\/[^/]+\//g, " ")))
    .map(w => w.replace(/\(\d+\)$/, "")));
  for (const [source, expected] of [[prior, ["call", "cut", "tall"]], [cached, ["call", "cut"]]]) {
    const known = new Set([...source].map(pronunciation));
    assert.deepEqual(targets.filter(w => source.has(w)).sort(), expected);
    assert.deepEqual(targets.filter(w => known.has(pronunciation(w))).sort(), expected);
    for (const word of expected) assert.ok(choices.some(c => c.words.slice(1).includes(word)));
  }
  const probes = targets.map(w => pronunciations({ text: w + ".", lexicon: [[w, dictionary.get(w)]] }));
  const old = rows.map(pronunciations);
  const drills = [...labialDrills(), ...waveDrills(), ...votDrills()].map(pronunciations);
  for (const key of ["planned", "teacher"]) {
    const overlaps = corpus => {
      const phones = new Set(corpus.flatMap(r => r[key]));
      return targets.filter((_, i) => phones.has(probes[i][key][0])).sort();
    };
    assert.deepEqual(overlaps(drills), []);
    assert.deepEqual(overlaps(old), ["call", "cut"]);
  }
});

test("every treatment has one stressed aspirated onset and controls have none", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const [group, rows] of Object.entries(panel)) {
    const contexts = { initial: 0, vowel: 0, consonant: 0 };
    for (const { target, text } of rows) {
      const lexicon = [...new Set(words(text))].map(w => [w, dictionary.get(w)]);
      const { line, guesses } = speech(text, { dictionary });
      assert.deepEqual(guesses, [], text);
      const teacher = prepare({ text, split: "probe", lexicon });
      assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
      const score = plan(line), found = events(score);
      assert.deepEqual(found.map(e => e.stop), group === "control" ? [] : [group], text);
      if (!found.length) continue;
      const a = dictionary.get(target);
      assert.equal(a[0], group.toUpperCase());
      assert.match(a[1], /1$/);
      const index = teacher.tokens.findIndex(t => t.word === target);
      assert.equal(teacher.tokens[index].stress, 1);
      const j = score.phones.findIndex(p => p.burst && p.start === found[0].release);
      assert.ok(score.phones[j].aspirated && score.phones[j].group === score.notes[index].group, text);
      const before = score.phones[j - 2];
      contexts[!before ? "initial" : before.symbol in vowel ? "vowel" : "consonant"]++;
    }
    if (group !== "control") {
      const n = rows.length / 8;
      assert.deepEqual(contexts, { initial: 2 * n, vowel: 3 * n, consonant: 3 * n });
    }
  }
});
