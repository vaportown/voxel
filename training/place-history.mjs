import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { grid as lyricGrid } from "./lyric.mjs";
import { grid as phaseGrid } from "./phase-song.mjs";
import { grid as shapeGrid } from "./shape-song.mjs";

export const read = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
export const words = text => text.toLowerCase().match(/[a-z]+/g) ?? [];
export const triples = tokens => tokens.slice(2).map((_, i) => tokens.slice(i, i + 3).join(" "));

export function history() {
  const sentences = new Set(), sequences = new Set();
  function collect(value) {
    if (typeof value === "string") {
      const tokens = words(value);
      sentences.add(tokens.join(" "));
      for (const triple of triples(tokens)) sequences.add(triple);
    } else if (Array.isArray(value?.words)) {
      collect(value.words.map(w => w.word).join(" "));
    } else if (value && typeof value === "object") Object.values(value).forEach(collect);
  }
  for (const name of ["challenge", "clarity-panel", "coda-lines", "confirm", "contact-lines",
    "conversation", "corpus", "extended", "generalization", "heldout", "lab-lines", "lab-lyrics",
    "novel", "phase-lines", "phrases", "practice", "search-lines", "shape-holdback", "shape-lines",
    "unseen", "transfer-words", "clarity-targets", "flow-lines", "cycle-lines", "dispersion-lines"]) collect(read(name));
  for (const { text } of [...phaseGrid("test"), ...phaseGrid("thirds"), ...shapeGrid()]) collect(text);
  for (const name of ["lyric", "lyric-confirm", "lyric-bass", "lyric-range", "lyric-landing"])
    for (const { text } of lyricGrid(name)) collect(text);
  for (const name of ["listening", "bar-lines"]) {
    const { frames, pairs } = read(name);
    for (const group of Object.values(pairs)) {
      for (const [i, pair] of group.entries())
        for (const word of pair) collect(frames[i].replace("_", word));
    }
  }
  const jet = read("jet-lines");
  for (const [i, pair] of jet.pairs.entries())
    for (const carrier of ["try", "type", "write"])
      for (const word of pair) collect(jet.frames[i].replace("@", carrier).replace("_", word));
  if (process.env.PLAN) {
    const drills = JSON.parse(readFileSync(process.env.PLAN)).slice(0, 450);
    assert.equal(drills.length, 450);
    collect(drills);
  }
  return { sentences, sequences };
}
