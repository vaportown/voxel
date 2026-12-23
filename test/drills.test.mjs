import test from "node:test";
import assert from "node:assert/strict";
import { parseDictionary } from "../english.mjs";
import { drills } from "../training/drills.mjs";
import { prepare } from "../training/phones.mjs";

test("the teacher receives the chosen dictionary variant with stress", () => {
  const dictionary = parseDictionary(
    "read R EH1 D\nread(2) R IY1 D\nhello HH AH0 L OW1",
  );
  const keys = ["hello", "read(2)", "read"];
  const [row] = drills(keys, dictionary, 2);
  assert.deepEqual(row.words, keys.slice(0, 2));
  assert.equal(row.syllables, 3);
  assert.deepEqual(
    prepare(row).tokens.map((t) => t.stress),
    [0, 1, 1],
  );
  assert.match(prepare(row).input, /iːd\.$/u);
  assert.throws(() => drills(["hi"], dictionary, 1));
  assert.throws(() => drills(["read", "read"], dictionary, 2));
  assert.throws(() => drills(keys, dictionary, 4));
});

test("dictionary pronunciations with no stressed vowel stay unstressed", () => {
  const dictionary = parseDictionary("word(2) W ER0 D\nhi HH AY1");
  const [row] = drills(["word(2)", "hi"], dictionary, 2);
  const manifest = prepare(JSON.parse(JSON.stringify(row)));
  assert.deepEqual(manifest.tokens.map(t => t.stress), [0, 1]);
  assert.equal(manifest.lexicon.length, 1);
  assert.equal(manifest.input, "wəd hˈI.");
});
