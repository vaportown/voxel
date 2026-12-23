import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { grid as lyrics } from "./lyric.mjs";
import { grid as phase } from "./phase-song.mjs";
import { prepare } from "./phones.mjs";
import { grid as melody } from "./shape-song.mjs";

const read = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const { frames, pairs } = read("jet-lines");
const carriers = { try: "ɪ", type: "p", write: "t" };
const normalize = text => text.toLowerCase().match(/[a-z]+/g)?.join(" ");
const prompt = (i, carrier, target) => frames[i].replace("@", carrier).replace("_", target);

test("eight matched word pairs give 48 distinct sentences across the three carriers", () => {
  const prior = new Set();
  function collect(value) {
    if (typeof value === "string") prior.add(normalize(value));
    else if (Array.isArray(value?.words)) collect(value.words.map(w => w.word).join(" "));
    else if (value && typeof value === "object") Object.values(value).forEach(collect);
  }
  for (const name of ["challenge", "clarity-panel", "coda-lines", "confirm", "contact-lines",
    "conversation", "corpus", "extended", "generalization", "heldout", "lab-lines", "lab-lyrics",
    "novel", "phase-lines", "phrases", "practice", "search-lines", "shape-holdback", "shape-lines",
    "transfer-words", "unseen", "flow-lines", "cycle-lines"]) collect(read(name));
  for (const { text } of [...phase("test"), ...phase("thirds"), ...melody()]) collect(text);
  for (const split of ["lyric", "lyric-confirm", "lyric-bass", "lyric-range", "lyric-landing"])
    for (const { text } of lyrics(split)) collect(text);
  for (const name of ["listening", "bar-lines"]) {
    const panel = read(name);
    for (const group of Object.values(panel.pairs))
      for (const [i, pair] of group.entries())
        for (const word of pair) collect(panel.frames[i].replace("_", word));
  }

  const targets = new Set(pairs.flat());
  assert.equal(targets.size, 16);
  assert.equal(pairs.length, 8);
  assert.equal(frames.length, 8);
  assert.equal(new Set(frames).size, 8);
  // Balance punctuation and target position within each earlier panel's four pairs.
  for (const block of [frames.slice(0, 4), frames.slice(4)])
    assert.equal(new Set(block.map(s => /_[.?]$/.test(s) + s.at(-1))).size, 4);
  const sentences = new Set();
  for (const [i, frame] of frames.entries()) {
    assert.match(frame, /^[A-Z][a-z]*(?: [a-z]+)* @ _(?: [a-z]+)*[.?]$/);
    assert.equal(pairs[i].length, 2);
    for (const target of pairs[i]) {
      assert.match(target, /^[a-z]+$/);
      for (const carrier of Object.keys(carriers)) {
        const text = normalize(prompt(i, carrier, target));
        assert.deepEqual(text.split(" ").filter(w => targets.has(w)), [target]);
        assert.ok(!prior.has(text), text);
        sentences.add(text);
      }
    }
  }
  assert.equal(sentences.size, 48);
});

test("each planned and teacher sentence contains one /s/ or /z/ after /aɪ/, /p/, or /t/", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const [i, pair] of pairs.entries()) {
    const [a, b] = pair.map(word => dictionary.get(word));
    assert.equal(a[0], "S");
    assert.deepEqual(b, ["Z", ...a.slice(1)]);
    assert.deepEqual(a.filter(p => /[012]$/.test(p)).map(p => p.at(-1)), ["1"]);
    for (const [carrier, last] of Object.entries(carriers)) {
      const inputs = pair.map((target, k) => {
        const text = prompt(i, carrier, target);
        const words = normalize(text).split(" ");
        const lexicon = [...new Set(words)].map(word => {
          assert.ok(dictionary.has(word), word);
          return [word, dictionary.get(word)];
        });
        const { line, guesses } = speech(text, { dictionary });
        assert.deepEqual(guesses, [], text);
        const teacher = prepare({ text, split: "probe", lexicon });
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
        const index = teacher.tokens.findIndex(t => t.word === target);
        assert.equal(teacher.tokens[index - 1].word, carrier);
        const symbol = k ? "z" : "s";
        assert.deepEqual(teacher.input.match(/[sz]/g), [symbol], text);
        const score = plan(line);
        const phones = score.phones;
        assert.deepEqual(phones.filter(p => /^[sz]$/.test(p.symbol)).map(p => p.symbol), [symbol], text);
        const j = phones.findIndex(p => p.group === score.notes[index].group);
        const p = phones[j], prev = phones[j - 1], next = phones[j + 1];
        assert.equal(p.symbol, symbol);
        assert.equal(p.voice > 0, Boolean(k));
        assert.ok(p.noise && !p.burst && p.linked && next.symbol in vowel, text);
        assert.equal(next.group, p.group);
        assert.ok(prev.linked && Math.abs(prev.end - p.start) < 1e-7, text);
        assert.equal(prev.symbol, last);
        if (carrier !== "try") assert.ok(prev.burst && prev.damped, text);
        const lead = phones.filter(q => q.group === score.notes[index - 1].group);
        assert.deepEqual(lead.filter(q => q.symbol in vowel).map(q => q.symbol), ["a", "ɪ"], text);
        return teacher.input;
      });
      assert.equal(inputs[0].replace("s", "z"), inputs[1]);
    }
  }
});
