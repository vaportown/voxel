import test from "node:test";
import assert from "node:assert/strict";
import { Singer, rate } from "../singer.mjs";
import { accent, accents, ranges } from "./shape-accent.mjs";

function setup(line, cfg, peak = -1) {
  const source = new Singer(line, { lead: 0 });
  const count = Math.ceil(source.frames / 240);
  const inputs = Array(count).fill(true);
  const rows = inputs.map((_, i) => new Float32Array(40).fill(
    i === 5 ? -5 : i === peak ? -20 : -65));
  accent(source, inputs, rows, cfg);
  return source;
}

// Read the commanded frequency at the end of the 60-sample smoothing ramp.
function pitchAt(source, t) {
  source.position = Math.round(rate * t);
  source.update(t);
  return 69 + 12 * Math.log2((source.inc + 60 * source.df) * rate / 440);
}

const near = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-7,
  `Expected ${expected}, got ${actual}`);
const note = [60, 0.2, "staɪ", { pitch: [54, 60, 54], onset: 0.12, coda: 0, gain: 1 }];

test("ignore a loud onset and keep the accent inside the diphthong", () => {
  const late = setup([note], accents.x0, 19);
  const early = setup([note], accents.x0, 12);
  near(pitchAt(early, 0.14), 60);
  assert.ok(pitchAt(late, 0.14) < 59.5);
  near(pitchAt(late, 0.18), 60);
  near(pitchAt(late, 0.2), 54);
});

test("centering and pitch expansion are independent and leave the score unchanged", () => {
  const line = [note], original = structuredClone(line);
  const peaks = { x0: 60, x1: 61.8, x2: 63, x3: 61.8, x4: 63 };
  for (const [id, cfg] of Object.entries(accents)) {
    const singer = setup(line, cfg, 19);
    near(pitchAt(singer, cfg.center ? 0.18 : 0.1), peaks[id]);
    assert.equal(singer.frames, 4800);
    assert.equal(singer.score.notes[0].speech, note[3]);
    assert.deepEqual(line, original);
  }
});

test("share edge pitch, reset across a pause, and reject singing", () => {
  const row = pitch => [pitch[1], 0.1, "ɑ", { pitch, onset: 0, coda: 0, gain: 1 }];
  const line = [row([55, 61, 58]), row([58, 56, 57]), [null, 0.1, ""], row([77, 77, 77])];
  const singer = setup(line, accents.x2);
  near(pitchAt(singer, 0.1), 58.5);
  near(pitchAt(singer, 0.35), 77);
  assert.throws(() => setup([[60, 0.15, "ɑ"]], accents.x1), /speech/);
});

test("pitch range probes preserve shared knots and reset at the next phrase", () => {
  const row = pitch => [pitch[1], 0.1, "ɑ", { pitch, onset: 0, coda: 0, gain: 1 }];
  const line = [row([55, 60, 58]), row([58, 56, 57]), [null, .1, ""], row([65, 65, 65])];
  const original = structuredClone(line);
  const knots = {
    rp0: [61.95, 58.65],
    rp1: [60 + 2 * Math.tanh(1.95 / 2), 58.65],
    rp2: [61.95, 58.3],
    rp3: [60.9, 58.65],
  };
  assert.deepEqual(Object.keys(ranges), Object.keys(knots));
  for (const [key, cfg] of Object.entries(ranges)) {
    const singer = setup(line, cfg);
    const [peak, join] = knots[key];
    near(pitchAt(singer, .05), peak);
    for (const t of [.099999, .1, .100001]) near(pitchAt(singer, t), join);
    near(pitchAt(singer, .35), 65);
    assert.deepEqual(line, original);
  }
});

test("the soft knee bounds large excursions in both directions at the vowel centroid", () => {
  for (const v of [40, 75]) {
    const line = [[v, .2, note[2], { ...note[3], pitch: [54, v, 54] }]];
    const singer = setup(line, ranges.rp1, 19);
    near(pitchAt(singer, .18), 54 + Math.sign(v - 54) * 5);
    near(pitchAt(singer, .2), 54);
  }
  for (const invalid of [{ edge: -1 }, { knee: NaN }])
    assert.throws(() => setup([note], { ...ranges.rp0, ...invalid }), /speech/);
});
