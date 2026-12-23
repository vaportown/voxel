import assert from "node:assert/strict";
import test from "node:test";
import { corePairs, result, stimulus, trials } from "../contrasts.mjs";
import { plan } from "../plan.mjs";

const speech = { mode: "speech", filter: "speech", set: "core", seed: 42 };
const song = { ...speech, mode: "singing", pitch: 67, filter: "sung" };

test("seed fixes order, left and right choices, and targets independently of voice", () => {
  const round = trials("core", 42);
  assert.deepEqual(round[0], {
    contrast: "sin · sing",
    choices: [["sin", "sɪn"], ["sing", "sɪŋ"]],
    target: 1,
  });
  assert.equal(round.map((t) => t.target).join(""), "110111010000");
  const responses = round.map(() => ({ choice: 0, replays: 1 }));
  const a = result(speech, responses);
  const b = result(song, responses);
  assert.equal(a.correct, 6);
  assert.deepEqual(a.answers, b.answers);
  assert.equal(a.pitch, null);
  assert.equal(b.pitch, 67);
});

test("every pair occurs once with exactly six targets on each side", () => {
  for (const set of ["core", "gestures"]) {
    const reference = trials(set, 1);
    assert.equal(reference.length, 12);
    const keys = (rows) => new Set(rows.map((t) => t.contrast));
    assert.equal(keys(reference).size, 12);
    for (const seed of [42, 7269, 999999]) {
      const order = trials(set, seed);
      assert.deepEqual(order, trials(set, seed));
      assert.notDeepEqual(order, reference);
      assert.deepEqual(keys(order), keys(reference));
      assert.equal(order.filter((t) => t.target === 0).length, 6);
      for (const { choices } of order) {
        assert.equal(choices.length, 2);
        assert.notEqual(choices[0][1], choices[1][1]);
      }
    }
  }
  assert.equal(corePairs.length, 12);
});

test("all readings plan as one syllable and only requested filters change", () => {
  for (const set of ["core", "gestures"]) {
    for (const { choices } of trials(set, 42)) {
      for (const [, ipa] of choices) {
        const [line, voice, filter] = stimulus(ipa, speech);
        assert.equal(plan(line).notes.length, 1);
        assert.equal(line[0][2], ipa);
        assert.deepEqual(voice, { detail: 1 });
        assert.equal(filter, true);
        assert.deepEqual(stimulus(ipa, { ...speech, filter: "dry" }), [
          line, { detail: 0 }, false,
        ]);
        for (const pitch of [60, 67]) {
          const score = [[pitch, 0.75, ipa]];
          assert.equal(plan(score).notes.length, 1);
          for (const [name, value] of [["dry", false], ["speech", true], ["sung", "sung"]]) {
            assert.deepEqual(stimulus(ipa, { ...song, filter: name, pitch }), [
              score, { detail: 0 }, value,
            ]);
          }
        }
      }
    }
  }
});

test("reports rebuild the key and retain only round settings and responses", () => {
  const rows = trials("core", 42).map(({ target }, i) => ({
    choice: i ? target : 1 - target,
    replays: i,
    correct: true,
    extra: "omit me",
  }));
  const report = result({ ...speech, extra: "omit me" }, rows);
  assert.equal(report.correct, 11);
  assert.equal(report.answers[0].correct, false);
  assert.equal(report.answers[11].replays, 11);
  assert.ok(!JSON.stringify(report).includes("omit me"));
  assert.throws(() => result(song, rows.slice(1)));
  for (const changes of [{ choice: 2 }, { replays: -1 }, { replays: 0.5 }])
    assert.throws(() => result(song, [{ ...rows[0], ...changes }, ...rows.slice(1)]));
});

test("reject invalid seeds, inventories, and audio settings", () => {
  for (const seed of [0, 1000000, 1.5, Infinity, "42", NaN])
    assert.throws(() => trials("core", seed));
  assert.throws(() => trials("unknown", 42));
  assert.throws(() => stimulus("ɑ", { ...speech, filter: "sung" }));
  assert.throws(() => stimulus("ɑ", { ...song, pitch: 59 }));
  assert.throws(() => stimulus("ɑ", { ...song, filter: "bad" }));
});
