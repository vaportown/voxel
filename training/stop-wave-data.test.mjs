import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { drills as labialDrills } from "./labial-data.mjs";
import { nuclei } from "./labial.mjs";
import { drills, example } from "./stop-wave-data.mjs";
import { stops } from "./stop-wave.mjs";

const rows = drills();

test("matched quartets cover each position and vowel in three training frames and one held out", () => {
  assert.equal(rows.length, 480);
  assert.equal(new Set(rows.map(r => r.input)).size, 480);
  const prior = new Set(labialDrills().flatMap(row => row.tokens.map(t => t.word)));
  const words = new Set(), frames = new Map();
  for (let i = 0; i < rows.length; i += 4) {
    const quartet = rows.slice(i, i + 4);
    assert.deepEqual(quartet.map(r => r.stop), ["p", "b", "t", "k"]);
    const { side, nucleus } = quartet[0];
    const key = side + nucleus;
    if (!frames.has(key)) frames.set(key, new Set());
    for (const row of quartet) {
      assert.equal(row.split, i < 360 ? "train" : "validation");
      assert.equal(row.side, side);
      assert.equal(row.nucleus, nucleus);
      assert.deepEqual(row.input.match(/[pbtdkɡ]/g), [row.stop]);
      assert.equal(row.input.replace(row.stop, "_"), quartet[0].input.replace("p", "_"));
      const token = row.tokens.find(t => t.ipa.includes(row.stop));
      assert.equal(token.stress, 1);
      assert.ok(!prior.has(token.word));
      words.add(token.word);
      frames.get(key).add(row.text.replace(token.word, "_"));
    }
  }
  assert.equal(words.size, 480);
  for (const side of ["onset", "coda"]) for (const nucleus of nuclei)
    assert.equal(frames.get(side + nucleus).size, 4);
});

test("classic speech plans the exact IPA order and one eligible stop without a dictionary", () => {
  for (const { text, tokens, side, stop, nucleus } of rows) {
    const { line, guesses } = speech(text);
    assert.deepEqual(guesses, []);
    const score = plan(line);
    assert.ok(score.seconds < 1.5);
    assert.equal(score.phones.filter(p => p.burst).length, 1);
    const symbols = score.phones.filter(p => !p.burst).map(p => p.symbol).join("");
    assert.equal(symbols, tokens.map(t => t.ipa).join("").replaceAll("ˈ", ""));
    assert.deepEqual(stops(score).map(e => [e.side, e.stop, e.nucleus]), [[side, stop, nucleus]]);
  }
});

test("teacher knots bracket the closure and release on both clocks", () => {
  const pcm = new Float32Array(24000);
  for (const row of [rows[0], rows.at(-1)]) {
    const edges = Array.from({ length: row.input.length + 1 }, (_, i) => .04 * (i + 1));
    const spans = row.segments.map(s => s.edges.map(i => edges[i]));
    const { line, score, knots } = example(row, spans, edges, pcm);
    assert.deepEqual(line, speech(row.text, { delivery: "classic" }).line);
    const [event] = stops(score);
    const at = row.input.indexOf(row.stop);
    const i = knots.findIndex(([t]) => t === event.start);
    assert.deepEqual(knots[i], [event.start, edges[at]]);
    assert.equal(knots[i + 1][0], event.release);
    assert.ok(edges[at] < knots[i + 1][1] && knots[i + 1][1] < edges[at + 1]);
    assert.deepEqual(knots[i + 2], [event.finish, edges[at + 1]]);
    assert.throws(() => example({ ...row, tokens: [] }, spans, edges, pcm), /phones/);
    assert.throws(() => example({ ...row, stop: "d" }, spans, edges, pcm), /transition/);
    assert.throws(() => example(row, spans, [], pcm), /alignment/);
    assert.throws(() => example(row, spans, edges, pcm.subarray(0, 100)), /outside/);
  }
});
