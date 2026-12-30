import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { renderSpeech, shapeLipReleases } from "voxel/cpu-speech";

const rate = 24000;
const scoreOf = text => plan(speech(text).line);
const power = x => x.reduce((sum,value) => sum + value * value, 0);
const voiced = score => Float32Array.from({length:Math.round(score.seconds*rate)},
  (_,i) => .1 * Math.sin(2 * Math.PI * i * 193 / rate));

test("only the closure and release of p change, on the input clock", () => {
  const score = scoreOf("/ðə/ /pɪp/");
  const original = structuredClone(score);
  const dry = renderSpeech(speech("/ðə/ /pɪp/").line);
  const a = dry.slice(), b = dry.slice();
  shapeLipReleases(a, score);
  shapeLipReleases(b, score);
  assert.deepEqual(a, b);
  assert.deepEqual(score, original);
  let changed = 0;
  const allowed = new Uint8Array(a.length);
  for (const p of score.phones) {
    if (p.symbol !== "p") continue;
    const lo = Math.ceil(p.start * rate), hi = Math.ceil(p.end * rate);
    allowed.fill(1,lo,hi);
    if (p.burst) {
      assert.ok(a.subarray(lo,hi).some((x,i)=>x!==dry[lo+i]));
      changed++;
    }
  }
  assert.equal(changed, 2);
  assert.ok(a.every((x,i)=>allowed[i] || x===dry[i]));
  assert.ok(a.every(x=>Math.abs(x)<=1));
  assert.ok(Math.abs(10*Math.log10(power(a)/power(dry)))<.05);
});

test("silence, sp, other stops, and sung /p/ need no speech correction", () => {
  const score = scoreOf("/ðə/ /pɪp/");
  const silent = new Float32Array(Math.round(score.seconds*rate));
  shapeLipReleases(silent,score);
  assert.equal(power(silent),0);
  for (const s of [scoreOf("/spɪt/"),scoreOf("/kæt/"),plan([[60,.4,"pɪp"]])]) {
    const a=voiced(s), x=a.slice();
    shapeLipReleases(a,s);
    assert.deepEqual(a,x);
  }
});

test("bounded input stays finite with loud vowels and short buffers", () => {
  const score = scoreOf("Pick the tip.");
  for(const n of [1, Math.round(score.phones[1].start * rate)+24, Math.round(score.seconds*rate)]){
    const x = Float32Array.from({length:n},(_,i)=>i%2?1:-1);
    shapeLipReleases(x,score);
    assert.ok(x.every(v=>Math.abs(v)<=1));
  }
});

test("retain unmasked openings and strong codas", () => {
  for(const text of ["/pɪ/", "/ɪp/"]){
    const score=scoreOf(text);
    const dry=voiced(score),wet=dry.slice();
    shapeLipReleases(wet,score);
    assert.deepEqual(wet,dry);
  }
});
