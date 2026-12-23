import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";

const read = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const { frames, pairs } = read("bar-lines");
const tokens = text => text.toLowerCase().match(/[a-z]+/g);
const places = { sz: ["S", "Z"], fv: ["F", "V"], th: ["TH", "DH"] };

test("24 paired contrasts cross a vowel and a stop context in 48 sentences", () => {
  assert.deepEqual(Object.keys(pairs), Object.keys(places));
  assert.equal(frames.length, 8);
  assert.equal(new Set(frames).size, 8);
  const prior = read("listening");
  const words = new Set(Object.values(prior.pairs).flat(2));
  const targets = new Set(Object.values(pairs).flat(2));
  assert.equal(targets.size, 18);
  const sentences = new Set();
  for (const [name, group] of Object.entries(pairs)) {
    assert.equal(group.length, frames.length);
    // The dental contrast uses one lexical pair in four paired contexts.
    assert.equal(new Set(group.flat()).size, name === "th" ? 2 : 8);
    for (const [i, frame] of frames.entries()) {
      assert.match(frame, /^[A-Z][a-z]*(?: (?:[a-z]+|_))+[.?]$/);
      assert.equal(frame.split("_").length, 2);
      assert.equal(new Set(group[i]).size, 2);
      if (i % 2) {
        assert.deepEqual(group[i], group[i - 1]);
        const previous = frames[i - 1].split(" "), current = frame.split(" ");
        const at = previous.findIndex(s => s.startsWith("_")) - 1;
        assert.ok(at >= 0);
        previous[at] = current[at];
        assert.deepEqual(previous, current);
      }
      for (const word of group[i]) {
        assert.ok(!words.has(word), word);
        const text = frame.replace("_", word);
        assert.deepEqual(tokens(text).filter(w => targets.has(w)), [word]);
        sentences.add(text);
      }
    }
  }
  assert.equal(sentences.size, 48);
});

test("Voxel plans and teacher inputs preserve each one-phone voicing contrast", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  for (const [group, items] of Object.entries(pairs)) {
    const [unvoiced, voiced] = places[group];
    let first = 0;
    for (const [i, pair] of items.entries()) {
      const [a, b] = pair.map(word => dictionary.get(word));
      assert.deepEqual(new Set([a[0], b[0]]), new Set([unvoiced, voiced]));
      assert.deepEqual(a.slice(1), b.slice(1));
      assert.deepEqual(a.filter(p => /[012]$/.test(p)).map(p => p.at(-1)), ["1"]);
      first += Number(a[0] === unvoiced);
      const inputs = pair.map(target => {
        const text = frames[i].replace("_", target);
        const words = tokens(text);
        const lexicon = [...new Set(words)].map(word => {
          assert.ok(dictionary.has(word), word);
          return [word, dictionary.get(word)];
        });
        const { line, guesses } = speech(text, { dictionary });
        const teacher = prepare({ text, split: "probe", lexicon });
        assert.deepEqual(guesses, [], text);
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
        const index = teacher.tokens.findIndex(t => t.word === target);
        const score = plan(line);
        const j = score.phones.findIndex(p => p.group === score.notes[index].group);
        const p = score.phones[j], previous = score.phones[j - 1];
        assert.equal(p.voice > 0, dictionary.get(target)[0] === voiced, text);
        assert.ok(p.noise && !p.burst && previous.linked, text);
        assert.ok(Math.abs(p.start - previous.end) < 1e-7, text);
        if (i % 2) {
          assert.ok(previous.burst && previous.damped, text);
          const other = tokens(frames[i - 1].replace("_", target));
          const k = words.indexOf(target) - 1;
          assert.equal(dictionary.get(words[k]).at(-2), dictionary.get(other[k]).at(-1));
        } else assert.ok(previous.symbol in vowel, text);
        return teacher.input;
      });
      assert.equal(inputs[0].length, inputs[1].length);
      assert.equal([...inputs[0]].filter((s, k) => s !== inputs[1][k]).length, 1);
    }
    assert.equal(first, 4);
  }
});
