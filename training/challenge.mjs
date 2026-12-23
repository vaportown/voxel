import { readFileSync } from "node:fs";
import { tokenize } from "../english.mjs";

const read = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));

function triples(text) {
  // Skip slash-delimited IPA in the practice sequences.
  const words =
    text
      .toLowerCase()
      .replace(/\/[^/]+\//gu, " ")
      .match(/[a-z]+(?:'[a-z]+)*/g) ?? [];
  return words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
}

export function challenge(rows = read("challenge")) {
  if (!Array.isArray(rows) || rows.length !== 44)
    throw Error("Expected 12 validation and 32 test sentences.");
  return validate(rows, 12);
}

export function confirm(rows = read("confirm")) {
  if (!Array.isArray(rows) || rows.length !== 32)
    throw Error("Expected 32 test sentences.");
  return validate(rows, 0);
}

export function generalization(rows = read("generalization")) {
  if (!Array.isArray(rows) || rows.length !== 32)
    throw Error("Expected 32 test sentences.");
  return validate(rows, 0, true);
}

function validate(rows, validation, final = false) {
  const seen = new Set();
  const prior = [
    "corpus",
    "conversation",
    "extended",
    "unseen",
    "novel",
    "practice",
  ];
  if (!validation) prior.push("challenge");
  if (final) prior.push("confirm");
  for (const name of prior) {
    for (const row of read(name)) {
      const text = row.text ?? row.words.map((w) => w.word).join(" ");
      for (const triple of triples(text)) seen.add(triple);
    }
  }

  const marks = { validation: new Set(), test: new Set() };
  for (const [i, row] of rows.entries()) {
    const split = i < validation ? "validation" : "test";
    if (row?.split !== split) throw Error("Expected validation rows first.");
    const { text } = row;
    if (
      typeof text !== "string" ||
      !/^[A-Z][a-z]*(?: (?:[a-z]+|I)){4,9}[.?]$/.test(text)
    )
      throw Error("Expected five to ten English words in row " + i);
    if (tokenize(text).some((token) => token.guessed))
      throw Error("Missing dictionary pronunciation in row " + i);
    for (const triple of triples(text)) {
      if (seen.has(triple))
        throw Error("Repeated three-word sequence " + triple);
      seen.add(triple);
    }
    marks[split].add(text.at(-1));
  }
  if ((validation && marks.validation.size !== 2) || marks.test.size !== 2)
    throw Error("Each split needs statements and questions.");
  return rows;
}
