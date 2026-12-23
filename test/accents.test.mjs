import assert from "node:assert/strict";
import test from "node:test";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { parseScore } from "../score.mjs";
import { speech } from "../speech.mjs";

const phones = (line) => line.map((note) => note[2]);
const say = (text, accent, dictionary) =>
  phones(speech(text, { accent, dictionary }).line);
const beat = (line) => line.map((note) => note.slice(0, 2));

test("defaults preserve ordinary speech and lyrics and reject unknown accents", () => {
  const text = "Let it be. Can you hear her?";
  const song = "C4 let D4 it E4 be F4 - R C4 sing";
  assert.deepEqual(speech(text), speech(text, { accent: "default" }));
  assert.deepEqual(parseScore(song), parseScore(song, { accent: "default" }));
  assert.deepEqual(phones(parseScore(song)), ["lɛt", "ɪt", "bi", "-", "", "sɪŋ"]);
  for (const accent of ["", "uk", "GB", "toString", 0, null, ["us"]]) {
    assert.throws(() => speech(text, { accent }), /Accent/);
    assert.throws(() => parseScore(song, { accent }), /Accent/);
  }
});

test("US taps respect stress, syllable side, and phrase boundaries", () => {
  assert.deepEqual(say("Water better", "us"), ["wɔ", "ɾɚ", "bɛɾ", "ɚ"]);
  assert.deepEqual(say("Let it", "us"), ["lɛɾ", "ɪt"]);
  assert.deepEqual(say("Let, it", "us"), ["lɛt", "", "ɪt"]);
  assert.deepEqual(say("Today", "us"), ["tə", "deɪ"]);
  assert.deepEqual(say("Can you sing", "us"), ["kæ̃n", "ju", "sɪ̃ŋ"]);
  assert.deepEqual(say("Wind", "us"), ["wɪ̃nd"]);
  const dictionary = parseDictionary("ready R EH1 D IY0\nready(2) R IY1 D IY0");
  assert.deepEqual(say("ready ready(2)", "us", dictionary), [
    "ɹɛɾ", "i", "ɹi", "ɾi",
  ]);
});

test("GB distinguishes coda, linking, and onset r and selected vowel sets", () => {
  assert.deepEqual(say("World park hear chair", "gb"), [
    "wɜːld", "pɑːk", "hɪə", "tʃɛə",
  ]);
  assert.deepEqual(say("Door is open", "gb"), ["dɔːɹ", "ɪz", "oʊ", "pən"]);
  assert.deepEqual(say("Door, is", "gb"), ["dɔː", "", "ɪz"]);
  assert.deepEqual(say("Door /n̩/", "gb"), ["dɔː", "n̩"]);
  assert.deepEqual(say("Mother is right", "gb"), ["mʌð", "əɹ", "ɪz", "ɹaɪt"]);
  assert.deepEqual(say("Mother", "gb"), ["mʌð", "ə"]);
  assert.deepEqual(say("Dog last pass cat", "gb"), ["dɒɡ", "lɑːst", "pɑːs", "kæt"]);
});

test("speech preserves explicit IPA, stress, and spelling warnings", () => {
  const explicit = "/wɔ.ˈtɚ/ /hɪɹ/ /sɪŋ/ /ˌn̩.ˈɜː/ /bɛt.ɚ/";
  const text = "Can you hear the better zorple?";
  const base = speech(text);
  assert.ok(base.guesses.includes("zorple"));
  const gestures = (line) => line.map(([, , , g]) => [g.pitch, g.gain]);
  for (const accent of ["us", "gb"]) {
    assert.deepEqual(speech(explicit, { accent }), speech(explicit));
    const result = speech(text, { accent });
    assert.deepEqual(result.guesses, base.guesses);
    assert.deepEqual(gestures(result.line), gestures(base.line));
  }
});

test("scored accents leave explicit notes, pitch, rests, and ties intact", () => {
  const score = "@120 C4 let D4 it E4 /bɝd/ F4 star G4 - A4 is B4 star R:2 C4 is C4 sing";
  const original = parseScore(score);
  const us = parseScore(score, { accent: "us" });
  const gb = parseScore(score, { accent: "gb" });
  assert.deepEqual(phones(us), [
    "lɛɾ", "ɪt", "bɝd", "stɑɹ", "-", "ɪz", "stɑɹ", "", "ɪz", "sɪ̃ŋ",
  ]);
  assert.deepEqual(phones(gb), [
    "lɛt", "ɪt", "bɝd", "stɑːɹ", "-", "ɪz", "stɑː", "", "ɪz", "sɪŋ",
  ]);
  for (const line of [us, gb]) {
    assert.deepEqual(beat(line), beat(original));
    assert.equal(plan(line).seconds, plan(original).seconds);
  }
});

test("tap and glottal timing follows speed in onsets and codas", () => {
  for (const rhythm of [0, 0.5, 1]) {
    const { line } = speech("/ɾɑʔ/ /ʔɑɾ/", { speed: 1.25, rhythm });
    assert.equal(line[0][3].onset, 0.026 / 1.25);
    assert.equal(line[0][3].coda, 0.058 / 1.25);
    assert.equal(line[1][3].onset, 0.058 / 1.25);
    assert.equal(line[1][3].coda, 0.026 / 1.25);
  }
});

test("syllabic consonants, nasal vowels, and /ɜ/ accept duration marks", () => {
  const duration = (ipa) => speech("/" + ipa + "/").line[0][1];
  for (const ipa of ["n̩", "m̩", "l̩", "ŋ̍", "ɛ̃", "ɜ"]) {
    const base = duration(ipa);
    assert.ok(base > 0);
    assert.equal(duration(ipa + "ː"), base * 1.5);
  }
  assert.equal(duration("ɛ̃"), duration("ɛ"));
  assert.equal(duration("ɜ"), duration("ɝ"));
});
