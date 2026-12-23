import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  auditSignals,
  coverage,
  inventory,
} from "../training/phonetic-audit.mjs";

test("training and practice cover distinct syllable positions", () => {
  const vowels = [
    ..."aeiouɑæɒɔəɚɛɝɪʊʌ",
    ..."aɪ eɪ aʊ oʊ ɔɪ ɪə ɛə ʊə".split(" "),
  ];
  const consonants = [..."bdfhɡjklmnŋpɹstvwzðʃʒθ", "tʃ", "dʒ"];
  const { training, practice } = coverage();
  assert.equal(training.sentences, 240);
  assert.equal(training.syllables, 1421);
  assert.equal(practice.sentences, 36);
  assert.equal(practice.syllables, 216);
  for (const [part, symbols] of Object.entries(inventory)) {
    const expected = part === "nucleus" ? vowels : consonants;
    assert.deepEqual([...symbols].sort(), [...expected].sort());
    for (const symbol of symbols) {
      assert.ok(Number.isInteger(training[part][symbol]));
      assert.ok(practice[part][symbol] > 0, part + " " + symbol);
    }
  }
  assert.equal(training.onset["tʃ"], 10);
  assert.equal(training.coda["dʒ"], 14);
  assert.equal(training.coda.b, 0);
  assert.equal(training.nucleus["ɪə"], 0);
});

test("practice uses unique explicit syllables with a terminal period", () => {
  const rows = JSON.parse(
    readFileSync(new URL("../training/practice.json", import.meta.url)),
  );
  const seen = new Set();
  for (const { text } of rows) {
    assert.match(text, /^(?:\/[^/\s]+\/ ){5}\/[^/\s]+\/\.$/u);
    for (const token of text.slice(0, -1).split(" ")) {
      assert.ok(!seen.has(token), token);
      seen.add(token);
    }
  }
});

test("each IPA contrast produces distinct raw and filtered speech and song", () => {
  assert.equal(auditSignals(), 3 * 24 * (2 + 3));
});
