import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { applyLabial, labial, nuclei, transitions, validateLabial } from "./labial.mjs";
import { families } from "./shape-render.mjs";
import { drills, example } from "./labial-data.mjs";
import { fit, observations } from "./labial-fit.mjs";
import { power } from "./phase-blend.mjs";

const planned = text => plan(speech(text).line);
const blank = () => new Float32Array(40).fill(-60);
const contexts = ["onset", "coda"];
function fixture() {
  return contexts.flatMap(side => nuclei.map(nucleus => {
    const knots = Array.from({ length: 8 }, () => new Float64Array(41));
    if (nucleus === "i") for (const knot of knots) knot[3] = knot[40] = 7;
    return { side, nucleus, knots };
  }));
}

test("labial settings cannot enable another renderer experiment", () => {
  for (const id of Object.keys(labial))
    for (const [name, grid] of Object.entries(families))
      if (name !== "labial") assert.ok(!Object.hasOwn(grid, id), id + " overlaps " + name);
});

test("a final release less than half a sample past the last hop has no extra frame", () => {
  const row = drills()[136];
  const edges = Array.from({ length: row.input.length + 1 }, (_, i) => .04 * i + .01);
  const spans = row.segments.map(s => s.edges.map(i => edges[i]));
  const { score, targets } = example(row, spans, edges, new Float32Array(32000));
  assert.equal(targets.length, 128);
  assert.ok(score.seconds > 1.28);
  const events = transitions(score);
  assert.equal(events.length, 2);
  for (const event of events)
    for (const { i } of event.frames) assert.equal(targets[i]?.length, 40, String(i));
});

test("disjoint nonwords balance both edges of all fifteen vowels", () => {
  const rows = drills();
  assert.equal(new Set(rows.map(r => r.input)).size, 240);
  const words = { train: new Set(), validation: new Set() };
  const counts = {};
  for (const row of rows) {
    const events = transitions(planned(row.text));
    assert.equal(events.length, 2);
    for (const word of row.input.split(" ")) if (word.includes("p"))
      words[row.split].add(word.replace(/[.?]$/, ""));
    for (const { side, nucleus, center, frames } of events) {
      const key = [row.split, side, nucleus].join("-");
      counts[key] = (counts[key] ?? 0) + 1;
      assert.ok(frames.every(({ i }) => !center.includes(i)));
      assert.ok(frames.some(f => f.k >= 4) && frames.some(f => f.k >= 2 && f.k <= 3));
    }
  }
  for (const word of words.train) assert.ok(!words.validation.has(word));
  for (const side of contexts) for (const v of nuclei) {
    assert.equal(counts["train-" + side + "-" + v], 12);
    assert.equal(counts["validation-" + side + "-" + v], 4);
  }
});

test("averaging weights each token once and shrinks toward the pooled trajectory", () => {
  const sample = { k: 4, error: new Float64Array(41).fill(20) };
  assert.equal(observations([sample, sample])[4][0], 12);
  assert.equal(observations([sample])[0], null);
  assert.throws(() => observations([{ ...sample, k: NaN }]));
  assert.throws(() => fit(fixture().slice(1)));
  const model = fit(fixture());
  assert.ok(model.onset.i[0][3] > model.onset.pooled[0][3]);
  assert.ok(model.onset.pooled[0][3] > model.onset.æ[0][3]);
  assert.ok(model.onset.i[0][3] < 7);
  model.onset.i[0][0] = Infinity;
  assert.throws(() => validateLabial(model));
});

test("condition only speech with adjacent /p/ and preserve power in the primary trial", () => {
  const model = fit(fixture());
  const score = planned("/ˈpi/ /ˈbæ/ /ˈkip/.");
  const events = transitions(score);
  assert.deepEqual(events.map(x => x.side), contexts);
  const rows = Array.from({ length: Math.ceil(score.seconds * 100) }, blank);
  const [pooled, conditioned, level] = Object.values(labial).map(m => applyLabial(events, rows, model, m));
  const edited = new Set(events.flatMap(e => e.frames.map(f => f.i)));
  for (const [i, r] of rows.entries()) {
    assert.equal(conditioned[i] !== r, edited.has(i));
    assert.ok(Math.abs(power(conditioned[i]) / power(r) - 1) < 2e-6);
    assert.ok(r.every(x => x === -60));
  }
  assert.notDeepEqual(pooled, conditioned);
  assert.notDeepEqual(conditioned, level);
  for (const line of [planned("/bæ/ /kæ/ /tæ/."), planned("/spaɪ/ /æmp/."), plan([[60, 1, "pæ"]])])
    assert.equal(applyLabial(transitions(line), rows, model, labial.pv1), rows);
  assert.throws(() => applyLabial(events, [], model, labial.pv1));
});

test("the zero-weight end of a shortened vowel never requests a ninth knot", () => {
  const { line } = speech("/pi/.");
  line[0][3].onset = .076;
  line[0][1] = .164;
  const [event] = transitions(plan(line, .03));
  assert.ok(event.frames.every(({ k }) => k < 8));
});
