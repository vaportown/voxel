import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { read, words } from "./place-history.mjs";
import { events } from "./vot.mjs";

const rows = read("feedback-train");
const shared = ["Now we say _.", "Who heard _ here?"];
const targets = rows.flatMap(row => row.words);
const benchmark = ["challenge", "confirm", "generalization"].flatMap(name =>
  read(name).filter(row => row.split === "test"));

test("12 training quartets and four development quartets have distinct words and neutral frames", () => {
  assert.equal(rows.length, 16);
  assert.equal(new Set([...shared, ...rows.map(row => row.frame)]).size, 18);
  assert.equal(new Set(targets).size, 64);
  assert.equal(benchmark.length, 96);
  const reserved = new Set(benchmark.flatMap(row => words(row.text)));
  for (const { frame, words: group } of rows) {
    assert.equal(group.length, 4);
    for (const target of group) {
      assert.match(target, /^[a-z]+$/);
      assert.ok(!reserved.has(target), target);
    }
    for (const carrier of [frame, ...shared]) {
      assert.match(carrier, /^[A-Z][a-z]*(?: [a-z]+)* _(?: [a-z]+)*[.?]$/);
      assert.ok([3, 4, 5, 6].includes(carrier.split(" ").length));
      assert.ok(words(carrier).every(w => !targets.includes(w)));
    }
  }
});

test("all three carriers preserve the stressed onset and exact CMUdict rhyme in every quartet", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const phones = w => dictionary.get(w)?.join(" ");
  const prior = new Set(benchmark.flatMap(row => words(row.text).map(phones)));
  assert.equal(new Set(targets.map(phones)).size, 64);
  // The development foil “tee” shares its pronunciation with “tea”.
  assert.deepEqual(targets.slice(0, 48).filter(w => prior.has(phones(w))), []);
  assert.deepEqual(targets.slice(48).filter(w => prior.has(phones(w))), ["tee"]);
  for (const { frame, words: group } of rows) {
    const first = dictionary.get(group[0]);
    assert.match(first[1], /1$/);
    for (const carrier of [frame, ...shared]) {
      const inputs = group.map((target, i) => {
        const symbol = "ptkg"[i];
        assert.deepEqual(dictionary.get(target), first.with(0, symbol.toUpperCase()));
        const text = carrier.replace("_", target);
        const lexicon = words(text).map(w => [w, dictionary.get(w)]);
        const { line, guesses } = speech(text, { dictionary });
        assert.deepEqual(guesses, [], text);
        const teacher = prepare({ text, lexicon });
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(note => note[2]), text);
        const index = teacher.tokens.findIndex(t => t.word === target);
        assert.equal(teacher.tokens[index].stress, 1, text);
        const score = plan(line);
        const found = events(score);
        assert.deepEqual(found.map(e => e.stop), i === 3 ? [] : [symbol], text);
        if (i === 0) assert.equal(found[0].vowelStart, score.notes[index].group.start, text);
        return teacher.input;
      });
      for (const [i, input] of inputs.entries())
        assert.equal(input, inputs[0].replace("p", "ptkɡ"[i]));
    }
  }
});
