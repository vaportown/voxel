import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { parseDictionary } from "../english.mjs";
import { dimensions, frames } from "../contour.mjs";
import { diphthongs, plan, vowel } from "../plan.mjs";
import { presets, rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { markWords, nuclei, vowelEdge, wordEdges } from "./nuclei.mjs";
import { power } from "./phase-blend.mjs";
import { sources, synthesize } from "./shape-source.mjs";

const flat = db => new Float32Array(40).fill(db);

function fixture(text) {
  const { line } = speech(text);
  const score = plan(markWords(line, text));
  const inputs = [...frames(line, Math.ceil(100 * score.seconds), score.lead, score, 4)];
  return { score, inputs, rows: inputs.map(x => flat(x ? -54 : -120)) };
}

test("word starts distinguish repeated words from syllables and preserve rests", () => {
  const dictionary = new Map([["radio", ["R", "EY1", "D", "IY0", "OW2"]]]);
  const text = "Radio radio, /aɪ.ə/.";
  const { line } = speech(text, { dictionary });
  const before = structuredClone(line);
  const marked = markWords(line, text, dictionary);
  assert.deepEqual(line, before);
  assert.deepEqual(marked.map(n => n[3]?.wordStart), [true,false,false,true,false,false,undefined,true,false]);
  assert.deepEqual(plan(marked).phones.map(p => [p.start,p.end,p.symbol]),
    plan(line).phones.map(p => [p.start,p.end,p.symbol]));
  assert.throws(() => markWords(line, "/ɪ/.", dictionary), /disagree/);
  assert.throws(() => markWords(line.slice(0,-1), text, dictionary), /Missing/);
  const { score, inputs, rows } = fixture("/aɪ.ə/, /aɪ.ə/.");
  assert.equal(wordEdges(score, inputs, rows, () => assert.fail("No lexical join")), rows);
});

test("alternate contexts break only at lexical joins and fade within the power and dB limits", () => {
  const { score, inputs, rows } = fixture("/aɪ.ə/ /ə/ /ə/, /eɪ/.");
  const before = structuredClone({ score, inputs, rows });
  const joins = [score.notes[2].start, score.notes[3].start];
  const split = joins.map(t => inputs.findIndex((x,i) => x && i*.01 >= t));
  const result = wordEdges(score, inputs, rows, isolated => {
    const expected = inputs.map((x,i) => {
      if (!x) return null;
      const alt = x.slice();
      const j = score.notes.findIndex(n => n.start <= i*.01 && i*.01 < n.end);
      if (j === 1 || j === 2) alt[dimensions-1] = 1;
      if (j === 2 || j === 3) alt[dimensions-2] = 1;
      return alt;
    });
    for (const i of split.reverse()) expected.splice(i, 0, null);
    assert.deepEqual(isolated, expected);
    return isolated.map(x => x ? flat(-90).fill(-14, 5, 16) : null);
  });
  assert.deepEqual({ score, inputs, rows }, before);
  assert.equal(result.length, rows.length);
  for (const [i, row] of result.entries()) {
    const d = Math.min(...joins.map(t => Math.abs(t - i*.01)));
    if (d >= .06 || !inputs[i]) {
      assert.equal(row, rows[i]);
      continue;
    }
    const cap = 1.5 * (1 + Math.cos(Math.PI * d / .06));
    assert.ok(row.every((value,k) => Math.abs(value - rows[i][k]) <= cap + 1e-5));
    assert.ok(Math.abs(power(row) / power(rows[i]) - 1) < 1e-6);
    if (d < .01) assert.ok(row[10] > rows[i][10] && row[30] < rows[i][30]);
  }
});

test("reject unmarked words, unmatched frames and incomplete predictions", () => {
  const text = "/i/ /ɑ/.";
  const { score, inputs, rows } = fixture(text);
  assert.throws(() => wordEdges(plan(speech(text).line), inputs, rows, () => []), /word starts/);
  assert.throws(() => wordEdges(score, inputs.slice(1), rows, () => []), /timed speech/);
  assert.throws(() => wordEdges(score, inputs, rows, () => []), /Incomplete/);
  for (const bad of [null, flat(-54).slice(1), flat(NaN), flat(-111), flat(1)]) {
    assert.throws(() => wordEdges(score, inputs, rows, xs => xs.map(() => bad)), /40 active bands/);
    assert.throws(() => wordEdges(score, inputs, rows.map(() => bad), xs => xs.map(() => flat(-54))), /40 active bands/);
  }
});

test("the moving vowel gate spans only the nucleus, ending before a coda or another syllable", () => {
  for (const pair of diphthongs) {
    const { phones } = fixture("/s" + pair + "t/ /" + pair + ".i/.").score;
    const [, a, b, closure, burst, c, d, next] = phones;
    assert.equal(a.end, b.start);
    assert.equal(vowelEdge(a, a.end, false), 0);
    const middle = vowelEdge(a, a.end, true);
    assert.ok(middle > .030);
    assert.equal(vowelEdge(b, b.start, true), middle);
    assert.equal(vowelEdge(a, a.start, true), 0);
    assert.equal(vowelEdge(b, closure.start, true), 0);
    assert.ok(burst.burst && c.start === d.group.start);
    assert.equal(vowelEdge(d, next.start, true), 0);
    assert.equal(vowelEdge(next, next.start, true), 0);
  }
  const [sung] = plan([[60, .2, "aɪ"]]).phones;
  assert.equal(vowelEdge(sung, sung.end, true), 0);
});

// Feed a fixed tone and chirp through the actual spectral projection without a learned predictor.
function render(line, mode) {
  const score = plan(line, 0);
  const source = {
    score, frames: Math.round(score.seconds * rate), position: 0, pi: 0, inc: 180/rate,
    controlsAt: () => presets.lyric,
    readPair(out) {
      for (let j = 0; j < out.length; j++, this.position++) {
        const i = this.position;
        while (score.phones[this.pi].end <= i/rate) this.pi++;
        this.phase = (i * this.inc) % 1;
        const noise = Math.sin(.02 * i * i);
        out[j] = this.excite(.15 * Math.sin(2 * Math.PI * this.phase) + .01 * noise, 0, noise, .5);
      }
    },
  };
  const inputs = Array(Math.ceil(source.frames / 240)).fill(true);
  const rows = inputs.map(() => flat(-52));
  const before = structuredClone({ score, rows });
  const pcm = synthesize(source, inputs, rows, { ...sources.z5, ...mode });
  assert.deepEqual({ score, rows }, before);
  assert.equal(pcm.length, source.frames);
  assert.ok(pcm.every(v => Math.abs(v) <= 1));
  return pcm;
}

test("continuous gating changes a spoken glide but preserves adjacent vowels and singing", () => {
  const note = (ipa, duration) => [57, duration, ipa, { pitch: [57,57,57], onset: 0, coda: 0, gain: 1 }];
  const glide = [note("aɪ", .24)];
  const baseline = render(glide, nuclei.njw);
  const moving = render(glide, nuclei.njv);
  const seam = Math.round(.58 * .24 * rate);
  assert.notDeepEqual(moving.subarray(seam-120, seam+120), baseline.subarray(seam-120, seam+120));
  assert.deepEqual(render(glide, nuclei.nj0), moving);
  for (const line of [[note("a", .14), note("ɪ", .10)], [[57, .24, "aɪ"]]])
    assert.deepEqual(render(line, nuclei.njv), render(line, nuclei.njw));
});

test("the two speech panels keep distinct diphthong and lexical boundaries", {
  skip: !process.env.CMUDICT,
}, () => {
  const dictionary = parseDictionary(readFileSync(process.env.CMUDICT, "utf8"));
  let joins = 0, hiatus = 0, glides = 0, affected = 0, interior = 0, resets = 0;
  for (const name of ["nuclei", "joins"]) {
    const groups = JSON.parse(readFileSync(new URL(name + "-lines.json", import.meta.url)));
    for (const text of Object.values(groups).flat()) {
      const { line } = speech(text, { dictionary });
      const { notes, phones } = plan(markWords(line, text, dictionary));
      const before = glides;
      for (const [i, n] of notes.entries()) {
        if (n.speech.wordStart && i) {
          joins++;
          if (!notes[i-1].group.coda.length && !n.group.onset.length) hiatus++;
        }
        if (diphthongs.includes(n.group.nucleus)) glides++;
      }
      if (glides > before) affected++;
      for (const p of phones) {
        if (!(p.symbol in vowel) || !diphthongs.includes(p.group.nucleus)) continue;
        for (let i = Math.floor(p.start * 100); i * .01 < p.end; i++) {
          const t = i * .01;
          if (t < p.start || vowelEdge(p, t, true) < .03) continue;
          interior++;
          if (vowelEdge(p, t, false) <= .015) resets++;
        }
      }
    }
  }
  assert.deepEqual([joins, hiatus, glides, affected, interior, resets], [505, 73, 168, 81, 1821, 503]);
});
