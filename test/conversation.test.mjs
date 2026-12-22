import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary, tokenize } from "../english.mjs";
import { syllable } from "../plan.mjs";

const corpus = JSON.parse(
  readFileSync(
    new URL("../training/conversation.json", import.meta.url),
    "utf8",
  ),
);

test("conversation splits hold out content words and preserve spoken word boundaries", () => {
  const seen = new Set();
  const lexicon = { train: new Set(), test: new Set() };
  const counts = { train: 0, test: 0 };
  for (const { split, text } of corpus) {
    assert.ok(Object.hasOwn(lexicon, split));
    assert.match(
      text,
      /^[A-Za-z]+(?:'[a-z]+)?(?: [A-Za-z]+(?:'[a-z]+)?){3,8}[.?!]$/,
    );
    const sentence = text.slice(0, -1).toLowerCase();
    assert.ok(!seen.has(sentence), text);
    seen.add(sentence);
    counts[split]++;
    const words = sentence.split(" ");
    const parts = tokenize(text);
    assert.deepEqual(parts.pop(), { pause: text.at(-1) });
    let index = -1;
    for (const part of parts) {
      assert.ok(!part.guessed, part.word);
      assert.ok([0, 1, 2].includes(part.stress));
      assert.doesNotThrow(() => syllable(part.ipa));
      if (!part.continuation) index++;
      assert.equal(part.word, words[index], text);
      lexicon[split].add(part.word);
    }
    assert.equal(index + 1, words.length);
  }
  assert.deepEqual(counts, { train: 64, test: 12 });
  const allowed = new Set(
    "this on have you i the we're did to what your my that they she is can".split(
      " ",
    ),
  );
  for (const word of lexicon.test) {
    if (lexicon.train.has(word)) assert.ok(allowed.has(word), word);
  }

  const flags = (text, dict) => tokenize(text, dict).map((p) => p.continuation);
  assert.deepEqual(flags("home home coming"), [
    undefined,
    undefined,
    undefined,
    true,
  ]);
  assert.deepEqual(flags("hello-hello"), [undefined, true, undefined, true]);
  assert.deepEqual(flags("42"), [undefined, true, undefined]);
  const dict = parseDictionary("into IH1 N T UW0");
  assert.deepEqual(flags("into into", dict), [
    undefined,
    true,
    undefined,
    true,
  ]);
});
