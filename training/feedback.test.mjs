import test from "node:test";
import assert from "node:assert/strict";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { applyFeedback, basis, curve, feedback, limits, onsets, validate } from "./feedback.mjs";
import { prepareStop, renderStop } from "./stop-wave.mjs";
import { examples } from "./feedback-render.mjs";

const table = limits.map((max,i) => Array.from({length:7}, (_,j) => max*Math.cos(i+2*j)));
const model = validate({ version:1, target:table, contrast:table });

test("all three frames stay on the same side of the word split", () => {
  const rows = examples();
  assert.equal(rows.length,48);
  assert.equal(new Set(rows.map(r => r.labels[0])).size,48);
  for (const row of rows) {
    const group = rows.filter(r => r.word === row.word);
    assert.equal(group.length,3);
    assert.ok(group.every(r => r.split === row.split));
  }
});

test("training basis reproduces the rendered waveform and preserves the rest of the signal", () => {
  const score = plan(speech("/pi/ /pæ/ /ku/.").line);
  const events = onsets(score);
  assert.equal(events.length,2);
  const pcm = Float32Array.from({ length:Math.round(24000*score.seconds) }, (_,i) => .9*Math.cos(.7*i));
  const actual = applyFeedback(pcm,score,model,feedback.fb1);
  const expected = pcm.slice();
  const offsets = table.flat().map(x => Math.expm1(Math.LN10*x/20));
  for (const event of events) {
    const patch = prepareStop(pcm,event);
    const matrix = basis(patch), { start, end } = patch;
    const reference = pcm.slice();
    renderStop(pcm,reference,patch,curve(table,1));
    for (let i=start; i<end; i++) {
      let x = pcm[i];
      for (let k=0; k<35; k++) x += matrix[(i-start)*35+k]*offsets[k];
      expected[i] = Math.max(-1,Math.min(1,x));
      assert.ok(Math.abs(expected[i]-reference[i]) <= 1.2e-7);
    }
  }
  assert.notDeepEqual(actual,pcm);
  assert.ok(actual.every((v,i) => Math.abs(v-expected[i]) <= 1.2e-7));
});

test("sung, unaspirated, and rival onsets stay intact and invalid weights fail", () => {
  for (const score of [plan([[60,1,"pi"]]), plan(speech("/spi/ /ti/ /ki/ /ɡi/ /ɪp/.").line)]) {
    assert.deepEqual(onsets(score),[]);
    const pcm = new Float32Array(120);
    assert.equal(applyFeedback(pcm,score,model,feedback.fb1),pcm);
  }
  for (const x of [NaN, Infinity, -4]) {
    const invalid = structuredClone(model);
    invalid.target[0][0] = x;
    assert.throws(() => validate(invalid),/gains/);
  }
});
