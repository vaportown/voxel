import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { syllable } from "../plan.mjs";
import { coverage } from "../training/coverage.mjs";
import { prepare } from "../training/phones.mjs";

const read = (name) =>
  JSON.parse(readFileSync(new URL("../training/" + name + ".json", import.meta.url)));
const rows = coverage().map(prepare);
const drills = rows.filter((r) => r.text.startsWith("/"));
const sentences = rows.filter((r) => !r.text.startsWith("/"));

test("the supplemental corpus uses distinct, alignable teacher inputs", () => {
  const trained = ["conversation", "extended", "practice"]
    .flatMap(read)
    .filter((row) => row.split !== "test")
    .map((row) => prepare(row).input);
  const alphabet = new Set(trained.join(""));
  const seen = new Set(trained);
  assert.equal(rows.length, 170);
  assert.equal(drills.length, 98);
  for (const { text, input, tokens, segments, mark, split } of rows) {
    assert.equal(split, "train");
    assert.ok(!seen.has(input), text);
    seen.add(input);
    assert.ok(input.length <= 510 && [...input].every((c) => alphabet.has(c)), input);
    assert.equal(mark, text.at(-1));
    assert.match(mark, /^[.?!]$/);
    assert.equal(segments.length, tokens.length);
    let cursor = 0;
    for (const [i, { edges: [start, a, b, end] }] of segments.entries()) {
      assert.equal(input.slice(cursor, start), i && !tokens[i].continuation ? " " : "");
      assert.ok(start <= a && a < b && b <= end);
      cursor = end;
    }
    assert.equal(input.slice(cursor), mark);
  }
});

function triples(text) {
  const words = text.toLowerCase().match(/[a-z]+(?:'[a-z]+)*/g) ?? [];
  return words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
}

test("new sentences share no three-word sequences with each other or earlier text", () => {
  const prior = [
    "corpus", "conversation", "extended", "unseen", "novel",
    "challenge", "confirm", "generalization",
  ];
  const seen = new Set();
  for (const row of prior.flatMap(read)) {
    const text = row.text ?? row.words.map((x) => x.word).join(" ");
    for (const triple of triples(text)) seen.add(triple);
  }
  assert.equal(sentences.length, 72);
  assert.equal(sentences.filter((r) => r.mark === "?").length, 24);
  for (const { text } of sentences) {
    assert.match(text, /^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,9}[.?]$/);
    for (const triple of triples(text)) {
      assert.ok(!seen.has(triple), triple);
      seen.add(triple);
    }
  }
});

test("voicing contrasts span initial, medial, and final positions in six vowels", () => {
  const starts = new Set();
  const medial = new Set();
  const ends = new Set();
  const releases = new Set();
  for (const { tokens } of drills) {
    const parts = tokens.map((token) => syllable(token.ipa));
    for (const [i, { onset, nucleus, coda }] of parts.entries()) {
      if (tokens[i].continuation)
        medial.add(parts[i - 1].nucleus + onset.join(""));
      else starts.add(onset.join("") + nucleus);
      ends.add(nucleus + coda.join(""));
      if (coda.length === 1 && "pbtdkɡ".includes(coda[0])) {
        const next = parts[i + 1];
        let kind;
        if (!next) kind = "end";
        else if (!next.onset.length) kind = "vowel";
        else if ("fsʃ".includes(next.onset[0])) kind = "friction";
        else if ("pbtdkɡ".includes(next.onset[0])) kind = "closure";
        else continue;
        releases.add(coda[0] + kind);
      }
    }
  }
  for (const phone of [..."pbtdkɡfvszʃʒθð", "tʃ", "dʒ"]) {
    for (const v of "iɛæɑʌu") {
      assert.ok(starts.has(phone + v), phone + v);
      assert.ok(medial.has(v + phone), v + phone);
      assert.ok(ends.has(v + phone), v + phone);
    }
  }
  for (const stop of "pbtdkɡ")
    for (const kind of ["end", "vowel", "friction", "closure"])
      assert.ok(releases.has(stop + kind), stop + kind);
  for (const start of ["stɹ", "spl", "skɹ", "θɹ", "pl", "dɹ"])
    assert.ok([..."iɛæɑʌu"].some((v) => starts.has(start + v)), start);
  for (const end of ["kst", "mpt", "ft", "ŋk", "ntʃ", "ndʒ"])
    assert.ok([..."iɛæɑʌu"].some((v) => ends.has(v + end)), end);
});
