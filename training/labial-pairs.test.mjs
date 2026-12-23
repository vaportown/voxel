import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { transitions } from "./labial.mjs";
import { prepare } from "./phones.mjs";
import { history, read, words } from "./place-history.mjs";

const { frames, pairs, foils } = read("labial-pairs");

test("32 new sentences use distinct targets in eight balanced contexts", () => {
  assert.deepEqual(Object.keys(pairs), ["onset", "coda"]);
  assert.equal(frames.length, 8);
  assert.equal(new Set(frames).size, 8);
  const { sentences } = history();
  const targets = new Set(Object.values(pairs).flat(2));
  assert.equal(targets.size, 32);
  for (const name of ["place-pairs", "listening", "bar-lines"]) {
    const panel = read(name);
    for (const frame of panel.frames) assert.ok(!frames.includes(frame), frame);
    for (const word of Object.values(panel.pairs).flat(2)) assert.ok(!targets.has(word), word);
  }
  for (const name of ["place-lines", "replicate-lines", "labial-lines"])
    for (const { target } of Object.values(read(name)).flat()) assert.ok(!targets.has(target), target);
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
        sentences.add(text);
      }
    }
  }
});

test("only /p/ changes at the intended edge with balanced /b/, /t/, and /k/ foils", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const totals = { b: 0, t: 0, k: 0 };
  for (const [edge, group] of Object.entries(pairs)) {
    const onset = edge === "onset", nuclei = new Set();
    const counts = { b: 0, t: 0, k: 0 };
    const releases = { open: 0, damped: 0, final: 0 };
    for (const [i, pair] of group.entries()) {
      const [a, b] = pair.map(w => dictionary.get(w));
      const index = onset ? 0 : a.length - 1;
      assert.equal(a[index], "P");
      assert.match(b[index], /^[BTK]$/);
      assert.deepEqual(b, a.with(index, b[index]));
      const foil = b[index].toLowerCase();
      assert.equal(foil, foils[edge][i]);
      counts[foil]++;
      totals[foil]++;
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
        assert.equal(teacher.input.match(/p/g)?.length ?? 0, k ? 0 : 1, text);
        const symbol = k ? foil : "p";
        const score = plan(line);
        assert.deepEqual(transitions(score).map(event => event.side), k ? [] : [edge], text);
        const { phones, notes } = score;
        const syllable = notes[teacher.tokens.findIndex(t => t.word === target)].group;
        const parts = phones.filter(p => p.group === syllable);
        const [closure, burst] = onset ? parts.slice(0, 2) : parts.slice(-2);
        assert.deepEqual([closure.symbol, burst.symbol], [symbol, symbol], text);
        assert.ok(!closure.burst && closure.linked && burst.burst, text);
        assert.equal(closure.end, burst.start);
        assert.equal(phones.filter(p => p.symbol === "p").length, k ? 0 : 2, text);
        releases[!burst.linked ? "final" : burst.damped ? "damped" : "open"]++;
        return teacher.input;
      });
      assert.equal(inputs[0].replace("p", foil), inputs[1]);
    }
    assert.deepEqual(Object.values(counts).sort(), [2, 3, 3]);
    assert.ok(nuclei.size >= (onset ? 8 : 6));
    assert.deepEqual(releases, onset ? { open: 16, damped: 0, final: 0 }
      : { open: 4, damped: 4, final: 8 });
  }
  assert.deepEqual(totals, { b: 5, t: 6, k: 5 });
});
