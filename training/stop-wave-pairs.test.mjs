import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname } from "node:path";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { trainingRows } from "./labial-cache.mjs";
import { prepare } from "./phones.mjs";
import { history, read, words } from "./place-history.mjs";
import { drills } from "./stop-wave-data.mjs";
import { stops } from "./stop-wave.mjs";

const { frames, pairs, stops: labels } = read("stop-wave-pairs");
const targets = new Set(Object.values(pairs).flat(2));
const reserved = new Set([...history().sentences].flatMap(words));
for (const panel of ["place-lines", "replicate-lines", "labial-lines", "stop-wave-lines"])
  for (const { text } of Object.values(read(panel)).flat())
    for (const word of words(text)) reserved.add(word);
for (const panel of ["place-pairs", "labial-pairs"])
  for (const word of Object.values(read(panel).pairs).flat(2)) reserved.add(word);

test("16 fresh word pairs balance all six contrasts across position and sentence type", () => {
  assert.deepEqual(Object.keys(pairs), ["onset", "coda"]);
  assert.deepEqual(Object.keys(labels), Object.keys(pairs));
  assert.equal(frames.length, 8);
  assert.equal(new Set(frames).size, 8);
  assert.equal(targets.size, 32);
  for (const name of ["listening", "bar-lines", "place-pairs", "labial-pairs"])
    for (const frame of read(name).frames) assert.ok(!frames.includes(frame), frame);
  for (const target of targets) {
    assert.match(target, /^[a-z]+$/);
    assert.ok(!reserved.has(target), target);
  }
  for (const [side, group] of Object.entries(pairs)) {
    assert.equal(group.length, frames.length);
    assert.equal(labels[side].length, frames.length);
    assert.deepEqual(new Set(labels[side]), new Set(["pb", "pt", "pk", "bt", "bk", "tk"]));
    for (const mark of [".", "?"]) {
      const subset = frames.flatMap((s, i) => s.endsWith(mark) ? [i] : []);
      assert.equal(subset.filter(i => frames[i].at(-2) === "_").length, 2);
      assert.equal(subset.flatMap(i => [...labels[side][i]]).sort().join(""), "bbkkpptt");
    }
    for (const [i, pair] of group.entries()) {
      assert.match(frames[i], /^[A-Z][a-z]*(?: [a-z]+)* _(?: [a-z]+)*[.?]$/);
      assert.equal(pair.length, 2);
      for (const target of pair) {
        const tokens = words(frames[i].replace("_", target));
        assert.deepEqual(tokens.filter(w => targets.has(w)), [target]);
      }
    }
  }
});

test("all 80 targets exclude cached training spellings and dictionary pronunciations", {
  skip: !process.env.CMUDICT || !process.env.PLAN,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const lines = Object.values(read("stop-wave-lines")).flat();
  const selected = [...targets, ...lines.map(r => r.target)];
  const rows = trainingRows(dirname(process.env.CMUDICT));
  const vocabulary = new Set(rows.flatMap(row => row.words ?? words(row.text))
    .map(word => word.replace(/\(\d+\)$/, "")));
  const phones = word => dictionary.get(word)?.join(" ");
  const prior = new Set([...vocabulary].map(phones));
  assert.equal(new Set(selected).size, 80);
  assert.equal(new Set(selected.map(phones)).size, 80);
  for (const word of selected) {
    assert.ok(!vocabulary.has(word), word);
    assert.ok(phones(word) && !prior.has(phones(word)), word);
  }
});

// Include IPA-only drills, which have no spelling to look up in CMUdict.
function pronunciations(row) {
  const { tokens, input } = prepare(row);
  const planned = [];
  for (const token of tokens) {
    if (!token.continuation) planned.push("");
    planned[planned.length-1] += token.ipa.replace(/[ˈˌ]/gu, "");
  }
  return { planned, teacher: input.slice(0, -1).split(" ") };
}

test("check whole-word phone strings against training, including the control overlap", {
  skip: !process.env.CMUDICT || !process.env.PLAN,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const panel = read("stop-wave-lines");
  const words = [...targets, ...Object.values(panel).flat().map(row => row.target)];
  const probes = words.map(w => pronunciations({ text: w + ".", lexicon: [[w, dictionary.get(w)]] }));
  const old = trainingRows(dirname(process.env.CMUDICT)).map(pronunciations);
  const current = drills().map(pronunciations);
  assert.ok(panel.control.some(row => row.target === "egg"));
  for (const name of ["planned", "teacher"]) {
    const overlaps = corpus => {
      const prior = new Set(corpus.flatMap(r => r[name]));
      return words.filter((_, i) => prior.has(probes[i][name][0]));
    };
    assert.deepEqual(overlaps(current), []);
    assert.deepEqual(overlaps(old), ["egg"]);
  }
});

test("Kokoro and Voxel exchange exactly one eligible stop on each native score", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  const prior = new Set([...reserved].map(w => dictionary.get(w)?.join(" ")));
  for (const [side, group] of Object.entries(pairs)) {
    const nuclei = new Set(), contexts = { open: [], damped: [], final: [] };
    for (const [i, pair] of group.entries()) {
      const [a, b] = pair.map(w => dictionary.get(w));
      const edge = side === "onset" ? 0 : a.length - 1;
      const symbols = labels[side][i];
      assert.equal((a[edge] + b[edge]).toLowerCase(), symbols);
      assert.deepEqual(b, a.with(edge, b[edge]));
      assert.equal(a.filter(phone => /[012]$/.test(phone)).length, 1);
      assert.match(a[side === "onset" ? 1 : edge - 1], /1$/);
      const inputs = pair.map((target, k) => {
        assert.ok(!prior.has(dictionary.get(target).join(" ")), target);
        const text = frames[i].replace("_", target);
        const lexicon = [...new Set(words(text))].map(w => {
          assert.ok(dictionary.has(w), w);
          return [w, dictionary.get(w)];
        });
        const { line, guesses } = speech(text, { dictionary });
        assert.deepEqual(guesses, [], text);
        const teacher = prepare({ text, split: "probe", lexicon });
        assert.deepEqual(teacher.tokens.map(t => t.ipa), line.map(n => n[2]), text);
        const stop = symbols[k];
        assert.deepEqual(teacher.input.match(/[pbtk]/g), [stop], text);
        const score = plan(line);
        const events = stops(score);
        assert.deepEqual(events.map(e => [e.stop, e.side]), [[stop, side]], text);
        nuclei.add(events[0].nucleus);
        const releases = score.phones.filter(p => "pbtk".includes(p.symbol) && p.burst);
        assert.deepEqual(releases.map(p => p.symbol), [stop], text);
        const [burst] = releases;
        assert.equal(burst.group, score.notes[teacher.tokens.findIndex(t => t.word === target)].group);
        contexts[!burst.linked ? "final" : burst.damped ? "damped" : "open"].push(stop);
        return teacher.input;
      });
      assert.equal(inputs[0].replace(symbols[0], symbols[1]), inputs[1]);
    }
    assert.equal(nuclei.size, 8);
    if (side === "onset") assert.equal(contexts.open.length, 16);
    else {
      assert.equal(contexts.open.sort().join(""), "bkpt");
      assert.equal(contexts.damped.sort().join(""), "bkpt");
      assert.equal(contexts.final.sort().join(""), "bbkkpptt");
    }
  }
});
