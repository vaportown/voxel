import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { speech } from "../speech.mjs";
import { plan } from "../plan.mjs";
import { rate } from "../tract.mjs";
import { applyField, caps, channels, field, inventory, mix, nodes, validateField } from "./field.mjs";
import { prompts } from "./field-render.mjs";

test("fixed acoustic corpus and all active speech landmarks", () => {
  const rows = prompts();
  assert.equal(rows.length,128);
  assert.equal(createHash("sha256").update(rows.map(r=>r.text).join("\n")).digest("hex"),
    "5dc0c19b903a51f76202d9a3a11fb303a5bde766b04d1689be35183c46c8206d");
  assert.equal(new Set(inventory).size, inventory.length);
  for (const row of rows) {
    const {line,guesses} = speech(row.text);
    assert.equal(row.split,"train");
    assert.deepEqual(guesses,[]);
    assert.deepEqual(row.tokens.map(t=>t.ipa),line.map(n=>n[2]));
    const score = plan(line);
    const points = nodes(score);
    assert.equal(points.filter(p=>p[1]).length,3*score.phones.length);
    assert.ok(points.every(([time,k],i)=> (!i || time>points[i-1][0]) && k>=0 && k<=inventory.length*3));
  }
});

test("constant gain, zero gain, inactive samples, and singing", () => {
  const score = plan(speech("/pɑ/ /sɪ/.").line);
  const points = nodes(score);
  const pcm = Float32Array.from({length:Math.round(score.seconds*rate)},(_,i)=>.2*Math.sin(i*.03));
  const bands = channels(pcm);
  const table = Array.from({length:caps.length*3},()=>Array(7).fill(2));
  const model = validateField({version:1, inventory, joint:table, sound:table, text:table});
  assert.deepEqual(mix(pcm,bands,points,table,0),pcm);
  assert.equal(applyField(pcm,plan([[60,1,"pi"]]),model,field.fd1),pcm);
  const out = applyField(pcm,score,model,field.fd1);
  assert.notDeepEqual(out,pcm);
  for (let i=0; i<pcm.length; i++) {
    if (i<points[0][0] || i>=points.at(-1)[0]) assert.equal(out[i],pcm[i]);
    if (i>=points[1][0] && i<points.at(-2)[0]) {
      const sum = bands.subarray(i*7,i*7+7).reduce((a,x)=>a+x,0);
      assert.ok(Math.abs(out[i]-pcm[i]-sum*(10**.1-1)) < 1e-7);
    }
  }
  table[0][2]=4;
  assert.throws(()=>validateField(model),/gains/);
});
