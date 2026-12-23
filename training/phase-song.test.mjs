import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { nuclei } from "./lab-song.mjs";
import { correct, grid } from "./phase-song.mjs";

test("the new lyrics have independent word triples and measurable notes", () => {
  const triples = (s) => {
    const words = s.toLowerCase().match(/[a-z']+/g) ?? [];
    return words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
  };
  const used = new Set();
  for (const file of ["challenge", "confirm", "generalization", "conversation", "extended",
    "unseen", "novel", "coda-lines", "contact-lines", "heldout", "phrases", "search-lines",
    "lab-lines", "lab-lyrics", "phase-lines", "corpus"]) {
    const data = JSON.parse(readFileSync(new URL(file + ".json", import.meta.url)));
    const collect = (obj) => {
      if (typeof obj === "string") {
        for (const phrase of triples(obj)) used.add(phrase);
      } else if (Array.isArray(obj?.words)) collect(obj.words.map((w) => w.word).join(" "));
      else if (obj && typeof obj === "object") Object.values(obj).forEach(collect);
    };
    collect(data);
  }
  const cases = [...grid("test"), ...grid("thirds")];
  assert.equal(cases.length, 96);
  for (const { text } of [...cases.slice(0, 12), ...cases.slice(48, 60)]) {
    for (const phrase of triples(text)) {
      assert.ok(!used.has(phrase), phrase);
      used.add(phrase);
    }
  }
  for (const { line } of cases)
    assert.ok([...nuclei(plan(line)).values()].some((g) => g.notes.length));
});

test("the upper register filter preserves edges and the narrow filter spares treble", () => {
  const size = 9600;
  const groups = new Map([[0, { start: 0, end: size / rate, notes: [{ windows: [2400] }] }]]);
  const tone = (i, f) => Math.sin(2 * Math.PI * i * f / rate);
  const input = Float32Array.from({ length: size }, (_, i) =>
    0.28 * tone(i, 400) + 0.1 * tone(i, 200) + 0.1 * tone(i, 4200));
  const power = (x, f) => {
    let v = 0;
    for (let i = 2400; i < 3360; i++) v += x[i] * tone(i, f);
    return Math.abs(v) / 480;
  };
  const cycles = (hz) => Float64Array.from({ length: size + 1 }, (_, i) => i * hz / rate);
  for (const name of ["upper", "narrow"]) {
    assert.deepEqual(correct(input, cycles(175), groups, name), input);
    const out = correct(input, cycles(400), groups, name);
    assert.deepEqual(out.slice(0, 720), input.slice(0, 720));
    assert.deepEqual(out.slice(-720), input.slice(-720));
    assert.ok(power(out, 200) < 0.005 && power(out, 400) > 0.28);
    assert.ok(name === "upper" ? power(out, 4200) < 0.005 : power(out, 4200) > 0.095);
  }
});

test("five cycle taps suppress half and third frequencies at matched power", () => {
  const size = 9600;
  const groups = new Map([[0, { start: 0, end: size / rate, notes: [{ windows: [2400] }] }]]);
  const tone = (i, f) => Math.sin(2 * Math.PI * i * f / rate);
  const input = Float32Array.from({ length: size }, (_, i) =>
    0.3 * tone(i, 450) + 0.1 * tone(i, 225) + 0.1 * tone(i, 150));
  const cycles = Float64Array.from({ length: size + 1 }, (_, i) => i * 450 / rate);
  const out = correct(input, cycles, groups, "thirds");
  const level = (f) => {
    let sum = 0;
    for (let i = 2400; i < 3360; i++) sum += out[i] * tone(i, f);
    return Math.abs(sum / 480);
  };
  assert.deepEqual(out.slice(0, 720), input.slice(0, 720));
  assert.ok(level(225) < .001 && level(150) < .001);
  assert.ok(Math.abs(level(450) - Math.sqrt(.11)) < .001);
});
