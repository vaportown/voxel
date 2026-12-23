import test from "node:test";
import assert from "node:assert/strict";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { applyVot, events, symbols, validate, vot } from "./vot.mjs";
import { drills, grid, measure, fit, report } from "./vot-fit.mjs";
import { detect } from "./vot-detect.mjs";

test("four carriers cover each full vowel and onset with separate validation words", () => {
  const rows = drills();
  assert.equal(new Set(rows.map(r => r.input)).size, 180);
  for (const [i, row] of rows.entries()) {
    const { line, guesses } = speech(row.text);
    assert.deepEqual(guesses, []);
    assert.equal(row.split, i < 135 ? "train" : "validation");
    assert.equal(row.stop, symbols[i%3]);
    const score = plan(line);
    const all = events(score);
    assert.deepEqual(all.map(e => [e.stop, e.nucleus]), [[row.stop, row.nucleus]]);
    score.phones.find(p => p.burst && p.symbol === row.stop).aspirated = false;
    assert.deepEqual(events(score), []);
  }
  assert.deepEqual(events(plan([[60, .5, "pi"]])), []);
});

test("release and voicing can move separately and combine on the original sample clock", () => {
  const e = { stop:"p", start:.035, release:.078, finish:.105, vowelStart:.105, vowelEnd:.270 };
  let seed = 42;
  const pcm = Float32Array.from({length:7200}, (_,i) => {
    const t = i/24;
    seed = (Math.imul(seed, 1664525)+1013904223)|0;
    return t < 80 ? 0 : t < 139 ? .07*seed/2147483648 : .2*Math.sin((t-139)*Math.PI*.4);
  });
  const pt = { advance:6, delay:-8 };
  const model = validate({version:1, p:pt, t:pt, k:pt});
  const original = pcm.slice();
  const ref = detect(pcm,e);
  assert.ok(ref);
  const values = measure(pcm, e);
  for (const mode of Object.values(vot)) {
    const out = applyVot(pcm,[e],model,mode);
    assert.deepEqual(out, applyVot(pcm,[e],model,mode));
    assert.equal(out.length,pcm.length);
    assert.deepEqual(out.slice(0,840),pcm.slice(0,840));
    assert.deepEqual(out.slice(4302),pcm.slice(4302));
    const marked = detect(out,e);
    assert.ok(marked);
    assert.equal(marked.burst-ref.burst,mode.release ? -6 : 0);
    assert.ok(mode.voice ? marked.voice < ref.voice-4 : marked.voice === ref.voice);
    const i = grid.findIndex(p => p.advance === (mode.release ? 6 : 0) && p.delay === (mode.voice ? -8 : 0));
    assert.deepEqual(marked,values[i]);
  }
  assert.deepEqual(pcm,original);
  assert.equal(applyVot(pcm,[],model,vot.vt1),pcm);
  const silent = new Float32Array(pcm.length);
  assert.deepEqual(applyVot(silent,[e],model,vot.vt1),silent);
  assert.throws(() => validate({...model, p:{advance:300,delay:0}}), /grid/);
});

test("fit rejects validation rows and charges missing detections against a fixed denominator", () => {
  const rows = symbols.map(stop => ({ stop, split:"train", target:{lag:36},
    grid:grid.map(p => p.delay ? null : { lag:30+p.advance, burst:40-p.advance, voice:70 }) }));
  const model = fit(rows);
  assert.deepEqual(model.p,{advance:6,delay:0});
  const summary = report(rows,model);
  assert.equal(summary.sm2.mae,6);
  assert.equal(summary.vt1.mae,0);
  assert.equal(summary.vt2.mae,6);
  rows[0].grid[grid.findIndex(p => p.advance===6 && !p.delay)] = null;
  assert.equal(report(rows,model).vt1.mae,40);
  assert.throws(() => fit([...rows,{split:"validation"}]), /split/);
  assert.throws(() => fit(rows.slice(1)), /detections/);
});
