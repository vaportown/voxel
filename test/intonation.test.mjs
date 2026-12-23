import assert from "node:assert/strict";
import test from "node:test";
import { tokenize } from "../english.mjs";
import { speech } from "../speech.mjs";

const modes = ["auto", "rise", "fall", "level", "fall-rise"];
const line = (text, intonation) => speech(text, { intonation }).line;
const ending = (text, intonation) => line(text, intonation).at(-1)[3].pitch;

test("automatic pitch uses punctuation and explicit endings override questions", () => {
  const yes = "Are you coming home?";
  const wh = "Where are you going?";
  assert.deepEqual(line(yes), line(yes, "auto"));
  assert.deepEqual(line(yes), line(yes, "rise"));
  assert.deepEqual(line(wh), line(wh, "fall"));
  assert.deepEqual(line(yes, "fall"), line("Are you coming home."));
  for (const text of [wh, yes, "Home.", "Home!", "Coming home"]) {
    const [, a, b] = ending(text, "rise");
    const [, c, d] = ending(text, "fall");
    const [start, dip, end] = ending(text, "fall-rise");
    assert.ok(b > a && d < c);
    assert.ok(start > dip && end > dip);
  }
});

test("intonation keeps timing, gain, and shared edges through phrases", () => {
  const text = "Hi, are you coming home? Where are you going?";
  const baseline = line(text);
  for (const mode of modes) {
    const notes = line(text, mode);
    assert.equal(notes.length, baseline.length);
    if (mode !== "level") assert.deepEqual(notes[0], baseline[0]);
    for (const [i, [center, duration, ipa, gesture]] of notes.entries()) {
      if (!gesture) {
        assert.deepEqual(notes[i], baseline[i]);
        continue;
      }
      const { pitch, ...timing } = gesture;
      const [, expectedDuration, expectedIpa, original] = baseline[i];
      assert.equal(center, pitch[1]);
      assert.equal(duration, expectedDuration);
      assert.equal(ipa, expectedIpa);
      assert.deepEqual({ ...timing, pitch: original.pitch }, original);
      if (notes[i - 1]?.[3]) assert.equal(pitch[0], notes[i - 1][3].pitch[2]);
    }
  }
});

test("level and zero expression hold the requested pitch, including commas", () => {
  for (const intonation of modes) {
    const { line } = speech("Hello, world. How are you?", {
      intonation,
      pitch: 220,
      expression: intonation === "level" ? 1.5 : 0,
    });
    for (const [, , , g] of line)
      if (g) assert.deepEqual(g.pitch, [57, 57, 57]);
  }
  for (const value of ["", "toString", "rising", null, 1, ["rise"]])
    assert.throws(() => line("Hi", value), /Intonation/);
});

test("spoken IPA uses explicit word stress and keeps unmarked slash syllables", () => {
  const stress = (text) => tokenize(text).map((t) => t.stress);
  assert.deepEqual(stress("/hə/ /loʊ/ /ˌɹid/ /hˈə/"), [1, 1, 2, 1]);
  assert.deepEqual(stress("/hə.ˈloʊ/"), [0, 1]);
  assert.deepEqual(stress("/ˌsɪŋ.ˈɡɪŋ/"), [2, 1]);
  assert.deepEqual(stress("/aˈɪ/"), [0, 1]);
  assert.deepEqual(line("/hˈəˌloʊ/"), line("/hˈə.ˌloʊ/"));
  assert.deepEqual(line("/hə.ˈloʊ/"), line("/həˈloʊ/"));
  const [weak, strong] = line("/həˈloʊ/");
  assert.ok(weak[3].gain < strong[3].gain);
  assert.equal(tokenize("/həˈloʊ/")[1].continuation, true);
  for (const bad of ["/həloʊ/", "/.hi/", "/hi./", "/hi..hi/", "/ˌˈhi/"])
    assert.throws(() => line(bad), /IPA/);
});

test("length marks change only the vowel span of spoken IPA", () => {
  const [plain, half, full, ascii] = ["", "ˑ", "ː", ":"].map(
    (mark) => line("/bit/ /bi" + mark + "t/.", "level")[1],
  );
  const nucleus = ([, d, , { onset, coda }]) => d - onset - coda;
  for (const [note, factor] of [
    [half, 1.25],
    [full, 1.5],
    [ascii, 1.5],
  ]) {
    assert.deepEqual(note[3], plain[3]);
    assert.ok(Math.abs(nucleus(note) / nucleus(plain) - factor) < 1e-8);
  }
  for (const invalid of ["/biːːt/", "/bːit/", "/bitː/"])
    assert.throws(() => line(invalid), /IPA/);
});
