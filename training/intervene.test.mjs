import assert from "node:assert/strict";
import test from "node:test";
import profile from "../contacts-profile.mjs";
import { speech } from "../speech.mjs";
import { renderWithProfile } from "../voice.mjs";
import { perturb, physicalNames, replaceBands, speakCase } from "./intervene.mjs";

const bands = (x) => new Float32Array(40).fill(x);
const rows = (peak) => Array.from({ length: 16 }, (_, i) => bands(-30 - 3 * Math.abs(i - peak)));
const phones = [
  { start: 0.02, end: 0.08, symbol: "p" },
  { start: 0.08, end: 0.11, symbol: "p", burst: true, aspirated: true },
  { start: 0.11, end: 0.15, symbol: "i" },
];

test("the sham path matches projection sample for sample, including controls", () => {
  const { line } = speech("Stop.");
  for (const voice of [{}, { effort: 0.7, scale: 0.95, breath: 0.4 }]) {
    const expected = renderWithProfile(line, voice, profile, "projection");
    assert.deepEqual(speakCase(line, profile, "base", null, voice), expected);
  }
});

test("release and onset shifts preserve power per band and stay local", () => {
  assert.equal(new Set(physicalNames).size, 8);
  for (const [name, delta] of Object.entries({
    early10: -1, early20: -2, late10: 1, late20: 2, onsetEarly: -1, onsetLate: 1,
  })) {
    const onset = name.startsWith("onset");
    const peak = onset ? 11 : 8;
    const before = rows(peak), after = rows(peak);
    perturb(after, phones, name);
    const levels = after.map((r) => r[0]);
    assert.equal(levels.indexOf(Math.max(...levels)), peak + delta, name);
    for (let b = 0; b < 40; b++) {
      const power = (data) => data.reduce((s, r) => s + 10 ** (r[b] / 10), 0);
      assert.ok(Math.abs(power(after) / power(before) - 1) < 1e-6);
      for (const [i, r] of after.entries())
        if (onset ? i < 8 || i >= 15 || b >= 8 : i < 2 || i >= 11)
          assert.equal(r[b], before[i][b]);
    }
  }
});

test("closure changes affect low bands before a voiceless release only", () => {
  for (const [name, change] of [["shutLow", -6], ["shutHigh", 6]]) {
    const data = rows(8), before = rows(8);
    perturb(data, phones, name);
    for (const [i, r] of data.entries())
      for (const [b, x] of r.entries())
        assert.equal(x, before[i][b] + (i >= 2 && i < 8 && b < 8 ? change : 0));
    const voiced = rows(8);
    perturb(voiced, phones.map((p) => ({ ...p, symbol: "b" })), name);
    assert.deepEqual(voiced, before);
  }
});

test("one-based oracle masks are complementary and never cross missing frames", () => {
  const oracle = new Map([0, 1, 2, 3, 4, null, 0].flatMap((kind, i) =>
    kind === null ? [] : [[i + 2, { kind, bands: bands(-20) }]],
  ));
  function result(name) {
    const data = Array.from({ length: 8 }, () => bands(-60));
    replaceBands(data, name, oracle);
    return data.map((r) => r[0]);
  }
  assert.deepEqual(result("all"), [-60, -20, -20, -20, -20, -20, -60, -20]);
  assert.deepEqual(result("stops"), [-60, -60, -60, -50, -30, -20, -60, -60]);
  for (const group of ["stops", "edges", "other", "cores"]) {
    const except = result("except" + group);
    assert.deepEqual(result(group).map((v, i) => v + except[i] + 60), result("all"));
  }
  assert.throws(() => result("unknown"));
  assert.throws(() => replaceBands(rows(8), "all", null));
  assert.throws(() => replaceBands(rows(8), "all", new Map([[0, oracle.get(2)]])));
});
