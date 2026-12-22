import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { speech } from "../speech.mjs";
import { tokenize } from "../english.mjs";
import { phrase, rhythmFeatures } from "../prosody.mjs";
import { plan } from "../plan.mjs";
import timing from "../timing.mjs";
import rhythm from "../rhythm.mjs";

const rows = JSON.parse(
  readFileSync(new URL("../training/conversation.json", import.meta.url)),
);
const example = "Can she borrow your bicycle?";
const settings = { pitch: 175, speed: 1, expression: 1 };

test("speech uses the measured planner for the same corpus and retains the original endpoint", () => {
  for (const { text } of rows) {
    const words = tokenize(text);
    const mark = words.pop().pause;
    const old = phrase(words, mark, settings, timing);
    assert.deepEqual(speech(text, { rhythm: 0 }).line, old);
    const { line, guesses } = speech(text);
    assert.deepEqual(guesses, []);
    assert.deepEqual(
      line,
      phrase(words, mark, { ...settings, rhythm: 1 }, timing, rhythm),
    );
    for (const [i, row] of line.entries()) {
      assert.deepEqual(row[3].pitch, old[i][3].pitch);
      assert.equal(row[2], old[i][2]);
    }
  }
  assert.notDeepEqual(
    speech(example).line,
    speech(example, { rhythm: 0 }).line,
  );
});

test("intermediate values interpolate the three intervals without moving pitch", () => {
  const rows = [0, 0.5, 1].map((rhythm) => speech(example, { rhythm }).line);
  for (const [i, row] of rows[1].entries()) {
    for (const value of [(x) => x[1], (x) => x[3].onset, (x) => x[3].coda]) {
      assert.ok(
        Math.abs(2 * value(row) - value(rows[0][i]) - value(rows[2][i])) <
          1e-10,
      );
    }
  }
  for (const value of [-0.1, 1.1, NaN, Infinity, "1"])
    assert.throws(() => speech(example, { rhythm: value }), /Rhythm/);
  for (const speed of [0.65, 1.6]) {
    const { phones } = plan(
      speech("How did you sleep? /ə/ /stɹɛŋθs/.", { speed }).line,
    );
    assert.ok(phones.every((p) => p.end > p.start));
  }
});

test("stress, word boundaries, and adjacent consonants are available without a word ID", () => {
  const tokens = tokenize("sleep here");
  const x = rhythmFeatures(tokens, 0);
  assert.equal(x.contactRight, 1);
  assert.equal(x.stressed, 1);
  assert.equal(rhythmFeatures(tokenize("sleep in"), 0).contactRight, 0);
  assert.equal(
    rhythmFeatures(
      tokenize("sleep, sleep").filter((t) => !t.pause),
      1,
    ).inside,
    0,
  );
  assert.equal(rhythmFeatures(tokenize("coming"), 1).inside, 1);
  assert.ok(!Object.hasOwn(x, "word"));
  assert.deepEqual(speech("Sleep. Sleep.").line[0], speech("Sleep.").line[0]);
});

test("direct weight edits alter only phrase-final codas and preserve the installed weights", async () => {
  const { variant } = await import("../training/variants.mjs");
  const weights = structuredClone(rhythm);
  const tokens = tokenize("I missed my flight");
  const calc = (kind) =>
    phrase(tokens, ".", { ...settings, rhythm: 1 }, timing, variant(kind));
  const base = calc("current");
  for (const name of ["noTail", "halfTail", "projected"]) {
    const rows = calc(name);
    assert.deepEqual(rows.slice(0, -1), base.slice(0, -1));
    assert.equal(rows.at(-1)[3].onset, base.at(-1)[3].onset);
    assert.ok(rows.at(-1)[3].coda <= base.at(-1)[3].coda);
  }
  assert.equal(variant("projected").last[2], 0.024);
  assert.equal(variant("projected").lastStress[2], 0);
  assert.throws(() => variant("unknown"));
  assert.deepEqual(rhythm, weights);
});
