import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { nuclei } from "./lab-song.mjs";
import { grid as phase } from "./phase-song.mjs";
import { grid as melody } from "./shape-song.mjs";
import { entryTimes } from "./lyric-entry.mjs";
import { grid, filters, panelFilters, subtract } from "./lyric.mjs";

test("each lyric has measurable notes and independent word triples", () => {
  function triples(text) {
    const words = text.toLowerCase().match(/[a-z']+/g) ?? [];
    return words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
  }
  const used = new Set();
  function collect(value) {
    if (typeof value === "string") triples(value).forEach(t => used.add(t));
    else if (Array.isArray(value?.words)) collect(value.words.map(w => w.word).join(" "));
    else if (value && typeof value === "object") Object.values(value).forEach(collect);
  }
  for (const file of ["challenge", "confirm", "generalization", "conversation", "extended",
    "unseen", "novel", "coda-lines", "contact-lines", "heldout", "phrases", "search-lines",
    "lab-lines", "lab-lyrics", "phase-lines", "shape-lines", "practice", "corpus"])
    collect(JSON.parse(readFileSync(new URL(file + ".json", import.meta.url))));
  for (const { text } of [...phase("test"), ...phase("thirds"), ...melody()]) collect(text);
  for (const [split, motif, tie] of [
    ["lyric", [0, 3, 7, 9, 5], -3],
    ["lyric-confirm", [0, 2, 5, 9, 7], 2],
    ["lyric-bass", [0, 5, 3, 2, 4], 1],
    ["lyric-range", [0, 4, 7, 2, 6], -2],
    ["lyric-landing", [0, 7, 4, 5, 2], 3],
  ]) {
    if (split === "lyric-range") {
      for (const file of ["clarity-panel", "clarity-targets", "shape-holdback", "shape-range", "phone-map"])
        collect(JSON.parse(readFileSync(new URL(file + ".json", import.meta.url))));
    }
    if (split === "lyric-landing")
      collect(JSON.parse(readFileSync(new URL("transfer-words.json", import.meta.url))));
    const cases = grid(split);
    assert.equal(cases.length, 48);
    for (const { text } of cases.slice(0, 12)) {
      for (const t of triples(text)) {
        assert.ok(!used.has(t), t);
        used.add(t);
      }
    }
    for (const { line, pitch } of cases) {
      assert.ok([...nuclei(plan(line)).values()].some(g => g.notes.length));
      assert.deepEqual(line.slice(0, 5).map(([n]) => n - pitch), motif);
      assert.equal(line.at(-1)[2], "-");
      assert.equal(line.at(-1)[0] - line.at(-2)[0], tie);
    }
  }
  assert.throws(() => grid("unknown"));
});

test("the fourth panel transfers the selected bass filter without retuning", () => {
  const { lowNotch, fullDepth } = panelFilters("lyric-bass");
  assert.deepEqual(panelFilters("lyric-range"), { lowNotch, fullDepth });
});

test("the landing panel balances six onsets at both pitches and durations", () => {
  assert.deepEqual(panelFilters("lyric-landing"), panelFilters("lyric-range"));
  const transfer = JSON.parse(readFileSync(new URL("transfer-words.json", import.meta.url)));
  const reserved = new Set(Object.values(transfer).flat().map(row => row.target));
  assert.equal(reserved.size, 48);
  const cases = grid("lyric-landing"); // Throws on any guessed pronunciation.
  for (const pitch of [53, 65]) for (const ms of [300, 500]) {
    const rows = cases.filter(row => row.pitch === pitch && row.ms === ms);
    assert.equal(rows.length, 12);
    const counts = {};
    for (const { line, text } of rows) {
      for (const word of text.toLowerCase().match(/[a-z]+/g)) assert.ok(!reserved.has(word), word);
      const times = entryTimes(line), { phones } = plan(line);
      assert.equal(times.length, 3, text);
      for (const time of times) {
        const { symbol } = phones.find(p => Math.abs(p.end + .01 - time) < 1e-7);
        counts[symbol] = (counts[symbol] ?? 0) + 1;
      }
    }
    assert.deepEqual(counts, { m: 6, n: 6, ɹ: 6, l: 6, w: 6, j: 6 });
  }
});

test("the three filters isolate their partials and preserve edges, low notes, and vowel power", () => {
  const tone = (i, hz) => Math.sin(2 * Math.PI * i * hz / rate);
  const input = Float32Array.from({ length: 9600 }, (_, i) =>
    .3 * tone(i, 450) + .1 * tone(i, 150) + .1 * tone(i, 225) + .1 * tone(i, 1575));
  const groups = new Map([[0, { start: 0, end: .4, notes: [{ windows: [2400] }] }]]);
  const clock = hz => Float64Array.from({ length: input.length + 1 }, (_, i) => i * hz / rate);
  const energy = pcm => pcm.slice(2400, 3360).reduce((sum, x) => sum + x*x, 0);
  function amplitude(pcm, hz) {
    let level = 0;
    for (let i = 2400; i < 3360; i++) level += pcm[i] * tone(i, hz);
    return Math.abs(level) / 480;
  }
  for (const [name, filter] of Object.entries(filters)) {
    assert.deepEqual(subtract(input, clock(200), groups, filter), input);
    const out = subtract(input, clock(450), groups, filter);
    assert.deepEqual(out.slice(0, 720), input.slice(0, 720));
    assert.deepEqual(out.slice(-720), input.slice(-720));
    assert.ok(Math.abs(energy(out) / energy(input) - 1) < 1e-6);
    assert.ok(amplitude(out, 450) > .3);
    assert.ok(amplitude(out, 150) < .001);
    assert.ok(name === "thirdNotch" ? amplitude(out, 225) > .09 : amplitude(out, 225) < .001);
    assert.ok(name === "wideNotch" ? amplitude(out, 1575) < .001 : amplitude(out, 1575) > .09);
  }
  assert.throws(() => subtract(input, clock(450).slice(1), groups, filters.lowNotch));
});

test("low depth reduces half-frequency energy and keeps the high register identical", () => {
  const bass = panelFilters("lyric-bass");
  assert.deepEqual(Object.keys(bass), ["lowNotch", "halfDepth", "fullDepth"]);
  assert.deepEqual(bass.lowNotch, panelFilters("lyric-confirm").lowNotch);
  const clock = hz => Float64Array.from({ length: 9601 }, (_, i) => i * hz / rate);
  const tone = (i, hz) => Math.sin(2 * Math.PI * i * hz / rate);
  const input = Float32Array.from({ length: 9600 }, (_, i) =>
    .3 * tone(i, 200) + .12 * tone(i, 100) + .08 * tone(i, 400));
  const groups = new Map([[0, { start: 0, end: .4, notes: [{ windows: [2400] }] }]]);
  const high = subtract(input, clock(400), groups, filters.lowNotch);
  assert.notDeepEqual(high, input);
  assert.deepEqual(subtract(input, clock(200), groups, bass.lowNotch), input);
  for (const filter of [bass.halfDepth, bass.fullDepth]) {
    assert.deepEqual(subtract(input, clock(400), groups, filter), high);
    const out = subtract(input, clock(200), groups, filter);
    let fundamental = 0, half = 0;
    for (let i = 2400; i < 3360; i++) {
      fundamental += out[i] * tone(i, 200);
      half += out[i] * tone(i, 100);
    }
    assert.ok(fundamental > 0);
    const expected = filter === bass.halfDepth ? .2 : 0;
    assert.ok(Math.abs(half / fundamental - expected) < 1e-5);
    assert.deepEqual(out.slice(0, 720), input.slice(0, 720));
    assert.deepEqual(out.slice(-720), input.slice(-720));
  }
});

test("the low filters leave short notes without measured vowels untouched", () => {
  const input = Float32Array.from({ length: 7200 }, (_, i) =>
    .2 * Math.sin(2 * Math.PI * i * 100 / rate) + .3 * Math.sin(2 * Math.PI * i * 200 / rate));
  const cycles = Float64Array.from({ length: input.length+1 }, (_, i) => i * 200 / rate);
  const groups = new Map([
    [0, { start: 0, end: .11, notes: [] }],
    [1, { start: .11, end: .3, notes: [{ windows: [4200] }] }],
  ]);
  for (const filter of Object.values(panelFilters("lyric-bass"))) {
    const out = subtract(input, cycles, groups, filter);
    assert.deepEqual(out.slice(0, .14 * rate), input.slice(0, .14 * rate));
    assert.ok(out.every(v => Math.abs(v) <= 1));
  }
});
