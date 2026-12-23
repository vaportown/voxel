import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname } from "node:path";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { trainingRows } from "./labial-cache.mjs";
import { prepare } from "./phones.mjs";
import { history, read, triples, words } from "./place-history.mjs";

function panels() {
  const field = read("field-lines");
  assert.deepEqual(Object.keys(field), ["first", "second"]);
  return [field.first, field.second, read("resynthesis-lines"), read("rebuild-lines"), read("restore-lines"),
    read("protect-lines"), read("retain-lines"), read("nuclei-lines"), read("joins-lines")];
}

test("field and resynthesis panels share no three-word sequence with training or earlier panels", () => {
  const { sequences } = history();
  const reserve = text => triples(words(text)).forEach(t => sequences.add(t));
  for (const name of ["place-lines", "replicate-lines", "labial-lines", "stop-wave-lines",
    "vot-lines", "vot-later", "feedback-lines"])
    for (const { text } of Object.values(read(name)).flat()) reserve(text);
  for (const name of ["place-pairs", "labial-pairs", "stop-wave-pairs"]) {
    const { frames, pairs } = read(name);
    for (const group of Object.values(pairs))
      for (const [i, pair] of group.entries())
        for (const word of pair) reserve(frames[i].replace("_", word));
  }
  for (const word of ["tip", "tick"]) reserve("Did she leave a " + word + " this time?");
  for (const word of ["palm", "calm"]) reserve("Should I water that " + word + " every morning?");
  for (const { frame, words } of [...read("vot-choices"), ...read("feedback-train")])
    for (const word of words)
      for (const line of [frame, "Now we say _.", "Who heard _ here?"]) reserve(line.replace("_", word));
  for (const { neutral, conversation } of read("feedback-repeat")) {
    reserve(neutral);
    reserve(conversation);
  }
  if (process.env.CMUDICT && process.env.PLAN)
    for (const { text } of trainingRows(dirname(process.env.CMUDICT))) reserve(text);

  for (const panel of panels()) {
    assert.deepEqual(Object.keys(panel), ["ordinary", "transitions"]);
    for (const lines of Object.values(panel)) {
      assert.equal(lines.length, 24);
      assert.equal(lines.filter(text => text.endsWith("?")).length, 12);
      for (const text of lines) {
        assert.match(text, /^[A-Z][a-z]*(?: [a-z]+){4,7}[.?]$/);
        for (const triple of triples(words(text))) {
          assert.ok(!sequences.has(triple), triple);
          sequences.add(triple);
        }
      }
    }
  }
});

test("every subset covers the English phone inventory and matches teacher and speech IPA", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const consonants = list => list.filter(x => !/\d/.test(x));
  for (const panel of panels()) {
    const initial = [], medial = [], final = [];
    for (const [group, lines] of Object.entries(panel)) {
      const vowels = new Set(), phones = new Set(), joins = new Set();
      for (const text of lines) {
        const lexicon = [...new Set(words(text))].map(w => [w, dictionary.get(w)]);
        const { line, guesses } = speech(text, { dictionary });
        assert.deepEqual(guesses, [], text);
        const teacher = prepare({ text, split: "probe", lexicon });
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);

        // Count dictionary phones so affricates count once and stop releases add no extra transitions.
        let previous, count = 0;
        for (const word of words(text)) {
          const seq = dictionary.get(word);
          initial.push(seq[0]);
          medial.push(...seq.slice(1, -1));
          final.push(seq.at(-1));
          for (const c of consonants(seq)) phones.add(c);
          for (const v of seq) if (v.endsWith("1")) vowels.add(v);
          if (previous && consonants([previous, seq[0]]).length === 2) {
            joins.add(previous + " " + seq[0]);
            count++;
          }
          previous = seq.at(-1);
        }
        if (group === "transitions") assert.ok(count > 0, text);
      }
      assert.equal(vowels.size, 15);
      assert.equal(phones.size, 24);
      if (group === "transitions") assert.ok(joins.size >= 60);
    }
    assert.deepEqual([initial, medial, final].map(list => new Set(consonants(list)).size), [22, 24, 21]);
  }
});
