import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { read, words } from "./place-history.mjs";
import { events } from "./vot.mjs";

const choices = read("vot-choices");

test("six native-timing quartets use 24 distinct words outside the neutral carriers", () => {
  assert.equal(choices.length, 6);
  assert.equal(new Set(choices.map(r => r.frame)).size, 6);
  const targets = new Set(choices.flatMap(r => r.words));
  assert.equal(targets.size, 24);
  for (const { frame, words: group } of choices) {
    assert.match(frame, /^[A-Z][a-z]*(?: [a-z]+)* _(?: [a-z]+)*[.?]$/);
    assert.ok(!words(frame).some(w => targets.has(w)));
    assert.equal(group.length, 4);
    for (const word of group) assert.match(word, /^[a-z]+$/);
  }
});

test("CMUdict, Kokoro, and Voxel change only the onset, with /ɡ/ as the untreated alternative", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const { frame, words: group } of choices) {
    const first = dictionary.get(group[0]);
    assert.match(first[1], /1$/);
    const inputs = group.map((word, i) => {
      const symbol = "ptkg"[i];
      assert.deepEqual(dictionary.get(word), first.with(0, symbol.toUpperCase()));
      const text = frame.replace("_", word);
      const lexicon = words(text).map(w => [w, dictionary.get(w)]);
      const { line, guesses } = speech(text, { dictionary });
      assert.deepEqual(guesses, [], text);
      const teacher = prepare({ text, split: "probe", lexicon });
      assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
      const score = plan(line);
      assert.deepEqual(events(score).map(e => e.stop), i === 3 ? [] : [symbol], text);
      return teacher.input;
    });
    for (const [i, input] of inputs.entries())
      assert.equal(input, inputs[0].replace("p", "ptkɡ"[i]));
  }
});
