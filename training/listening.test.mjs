import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { corePairs } from "../contrasts.mjs";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { grid as lyrics } from "./lyric.mjs";
import { grid as phase } from "./phase-song.mjs";
import { prepare } from "./phones.mjs";
import { grid as melody } from "./shape-song.mjs";

const read = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const { frames, pairs } = read("listening");
const normalize = text => text.toLowerCase().match(/[a-z]+/g)?.join(" ");

test("64 distinct sentences hold context constant within each contrast", () => {
  const prior = new Set();
  function collect(value) {
    if (typeof value === "string") prior.add(normalize(value));
    else if (Array.isArray(value?.words)) collect(value.words.map(w => w.word).join(" "));
    else if (value && typeof value === "object") Object.values(value).forEach(collect);
  }
  for (const name of ["challenge", "clarity-panel", "coda-lines", "confirm", "contact-lines",
    "conversation", "corpus", "extended", "generalization", "heldout", "lab-lines", "lab-lyrics",
    "novel", "phase-lines", "phrases", "practice", "search-lines", "shape-holdback", "shape-lines",
    "transfer-words", "unseen"]) collect(read(name));
  for (const { text } of [...phase("test"), ...phase("thirds"), ...melody()]) collect(text);
  for (const split of ["lyric", "lyric-confirm", "lyric-bass", "lyric-range", "lyric-landing"])
    for (const { text } of lyrics(split)) collect(text);

  const targets = new Set(Object.values(pairs).flat(2));
  assert.equal(targets.size, 64);
  assert.equal(frames.length, 8);
  assert.equal(frames.filter(s => s.endsWith("?")).length, 4);
  assert.equal(frames.filter(s => /_[.?]$/.test(s)).length, 4);
  const prompts = new Set();
  for (const group of Object.values(pairs)) {
    assert.equal(group.length, frames.length);
    for (const [i, pair] of group.entries()) {
      assert.equal(pair.length, 2);
      assert.ok(!corePairs.some(words => words.every(([w]) => pair.includes(w))));
      for (const target of pair) {
        const text = normalize(frames[i].replace("_", target));
        assert.deepEqual(text.split(" ").filter(w => targets.has(w)), [target]);
        assert.ok(!prior.has(text), text);
        prompts.add(text);
      }
    }
  }
  assert.equal(prompts.size, 64);
});

test("each pair changes only the voicing of one onset or coda in CMUdict", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const voiced = { P: "B", T: "D", K: "G", F: "V", S: "Z" };
  for (const [group, items] of Object.entries(pairs)) {
    const edge = group.startsWith("onset") ? 0 : -1;
    const stops = group.endsWith("Stops");
    const places = new Set();
    let voicelessFirst = 0;
    for (const [i, pair] of items.entries()) {
      const [a, b] = pair.map(word => dictionary.get(word));
      const left = a.at(edge), right = b.at(edge);
      const unvoiced = Object.hasOwn(voiced, left) ? left : right;
      assert.equal(voiced[unvoiced], unvoiced === left ? right : left);
      voicelessFirst += Number(unvoiced === left);
      places.add(unvoiced);
      assert.deepEqual(a.filter(p => /[012]$/.test(p)).map(p => p.at(-1)), ["1"]);
      assert.deepEqual(a.map((p, j) => j === (edge ? a.length - 1 : 0) ? right : p), b);
      const inputs = pair.map(target => {
        const text = frames[i].replace("_", target);
        const lexicon = [...new Set(normalize(text).split(" "))].map(word => {
          assert.ok(dictionary.has(word), word);
          return [word, dictionary.get(word)];
        });
        const { line, guesses } = speech(text, { dictionary });
        assert.deepEqual(guesses, [], text);
        const teacher = prepare({ text, split: "probe", lexicon });
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(note => note[2]));
        assert.ok(teacher.input.endsWith(text.at(-1)) && teacher.input.length <= 510);
        return teacher.input;
      });
      assert.equal(inputs[0].length, inputs[1].length);
      assert.equal([...inputs[0]].filter((p, j) => p !== inputs[1][j]).length, 1);
    }
    assert.equal(voicelessFirst, 4);
    assert.deepEqual(places, new Set(stops ? ["P", "T", "K"] : ["F", "S"]));
  }
});
