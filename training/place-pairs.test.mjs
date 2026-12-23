import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { prepare } from "./phones.mjs";
import { matchStopClock } from "./place-clock.mjs";
import { history, read, words } from "./place-history.mjs";

const { frames, pairs } = read("place-pairs");

test("16 contrasts use distinct words and 32 new sentences with balanced target positions", () => {
  assert.deepEqual(Object.keys(pairs), ["onset", "coda"]);
  assert.equal(frames.length, 8);
  assert.equal(new Set(frames).size, 8);
  const { sentences } = history();
  const prompts = new Set();
  const targets = new Set(Object.values(pairs).flat(2));
  assert.equal(targets.size, 32);
  for (const { target } of Object.values(read("place-lines")).flat())
    assert.ok(!targets.has(target), target);
  for (const mark of [".", "?"]) {
    const contexts = frames.filter(s => s.endsWith(mark));
    assert.equal(contexts.length, 4);
    assert.equal(contexts.filter(s => s.at(-2) === "_").length, 2);
  }
  for (const group of Object.values(pairs)) {
    assert.equal(group.length, frames.length);
    for (const [i, pair] of group.entries()) {
      assert.match(frames[i], /^[A-Z][a-z]*(?: [a-z]+)* _(?: [a-z]+)*[.?]$/);
      assert.equal(pair.length, 2);
      for (const target of pair) {
        assert.match(target, /^[a-z]+$/);
        const tokens = words(frames[i].replace("_", target));
        assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
        const text = tokens.join(" ");
        assert.ok(!sentences.has(text), text);
        prompts.add(text);
      }
    }
  }
  assert.equal(prompts.size, 32);
});

test("CMUdict, the teacher, and the planner swap only /p/ and /k/ at the intended edge", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  assert.deepEqual(pairs.onset[0], ["palm", "calm"]);
  assert.deepEqual(pairs.coda[0], ["tip", "tick"]);
  for (const [edge, group] of Object.entries(pairs)) {
    const onset = edge === "onset", nuclei = new Set();
    const releases = { aspirated: 0, damped: 0, final: 0 };
    for (const [i, pair] of group.entries()) {
      const [a, b] = pair.map(w => dictionary.get(w));
      const index = onset ? 0 : a.length - 1;
      assert.equal(a[index], "P");
      assert.deepEqual(b, a.with(index, "K"));
      const stress = a.filter(s => /[012]$/.test(s));
      assert.equal(stress.length, 1);
      assert.match(stress[0], /1$/);
      nuclei.add(stress[0]);
      const inputs = pair.map((target, k) => {
        const text = frames[i].replace("_", target);
        const lexicon = [...new Set(words(text))].map(w => {
          assert.ok(dictionary.has(w), w);
          return [w, dictionary.get(w)];
        });
        const { line, guesses } = speech(text, { dictionary });
        assert.deepEqual(guesses, [], text);
        const teacher = prepare({ text, split: "probe", lexicon });
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
        assert.ok(teacher.input.endsWith(text.at(-1)) && teacher.input.length <= 510);
        const symbol = k ? "k" : "p";
        assert.deepEqual(teacher.input.match(/[pk]/g), [symbol], text);
        const { phones, notes } = plan(line);
        const syllable = notes[teacher.tokens.findIndex(t => t.word === target)].group;
        const stops = phones.filter(p => p.symbol === "p" || p.symbol === "k");
        assert.deepEqual(stops.map(p => [p.symbol, p.burst]), [[symbol, false], [symbol, true]], text);
        const [closure, burst] = stops;
        assert.ok(closure.group === syllable && burst.group === syllable && closure.linked);
        assert.equal(closure.end, burst.start);
        const j = phones.indexOf(closure), before = phones[j - 1], after = phones[j + 2];
        const offset = onset ? closure.start - syllable.begin : burst.end - syllable.finish;
        assert.ok(Math.abs(offset) < 1e-7, text);
        if (target === "palm" || target === "calm")
          assert.ok(before.linked && before.burst && before.symbol === "t", text);
        if (target === "tip" || target === "tick") assert.equal(after.symbol, "ð", text);
        if (!after) {
          assert.ok(!burst.linked && !onset);
          releases.final++;
        } else {
          assert.ok(burst.linked && Math.abs(burst.end - after.start) < 1e-7, text);
          const open = after.symbol in vowel || after.symbol === "ɹ" || after.symbol === "j";
          assert.equal(burst.aspirated, open, text);
          assert.equal(burst.damped, !open, text);
          releases[open ? "aspirated" : "damped"]++;
        }
        return teacher.input;
      });
      assert.equal(inputs[0].replace("p", "k"), inputs[1]);
    }
    assert.ok(nuclei.size >= (onset ? 8 : 6));
    assert.deepEqual(releases, onset ? { aspirated: 16, damped: 0, final: 0 }
      : { aspirated: 4, damped: 4, final: 8 });
  }
});

test("the diagnostic can hold the /p/ clock and vary only one segment", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const line = s => speech(s, { dictionary }).line;
  let changed = 0;
  for (const group of Object.values(pairs)) {
    for (const [i, pair] of group.entries()) {
      const [a, b] = pair.map(w => line(frames[i].replace("_", w)));
      assert.deepEqual(matchStopClock(a, a, "p"), a);
      const matched = matchStopClock(a, b, "k");
      assert.deepEqual(matched.map(n => n[2]), b.map(n => n[2]));
      assert.deepEqual(matched.map(n => n.with(2, "")), a.map(n => n.with(2, "")));
      if (plan(b).seconds !== plan(matched).seconds) changed++;
      assert.throws(() => matchStopClock(b, a, "p"), /single/);
      assert.throws(() => matchStopClock(a, a, "k"), /context/);
    }
  }
  assert.ok(changed > 0);
});
