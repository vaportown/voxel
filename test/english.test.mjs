import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { parseDictionary, pronounce, tokens } from "../tools/english.mjs";
import { parseScore } from "../score.mjs";
import { plan } from "../plan.mjs";

const fixture = `
;;; A small pronunciation list written for these tests
SILENT S AY1 L AH0 N T
night N AY1 T
holy HH OW1 L IY0
heaven HH EH1 V AH0 N
singing S IH1 NG IH0 NG
choir K W AY1 ER0
angels EY1 N JH AH0 L Z
christmas K R IH1 S M AH0 S
church CH ER1 CH
starlight S T AA1 R L AY2 T
read R EH1 D # past
read(2) R IY1 D
'tis T IH1 Z
a.m. EY1 EH1 M
sh SH
`;
const dictionary = parseDictionary(fixture);
const line = (text) => tokens(pronounce(text, dictionary));

test("CMUdict IPA tokens feed the same score parser and phrase plan as hand-written IPA", () => {
  const lyrics = line("Silent night, holy night.");
  assert.equal(lyrics, "/saɪ/ /lənt/ /naɪt/ /hoʊ/ /li/ /naɪt/");
  const notes = parseScore(
    lyrics
      .split(" ")
      .map((token) => "C4 " + token)
      .join(" "),
  );
  assert.equal(plan(notes).notes.length, 6);
});

test("preserve stress, consecutive vowels, affricates, /ŋ/ and short vowel codas", () => {
  assert.deepEqual(pronounce("starlight", dictionary), [
    { word: "starlight", ipa: "stɑɹ", stress: 1 },
    { word: "starlight", ipa: "laɪt", stress: 2 },
  ]);
  assert.equal(
    line("heaven singing choir"),
    "/hɛv/ /ən/ /sɪŋ/ /ɪŋ/ /kwaɪ/ /ɚ/",
  );
  assert.equal(
    line("Angels! Christmas church"),
    "/eɪn/ /dʒəlz/ /kɹɪs/ /məs/ /tʃɝtʃ/",
  );
});

test("select alternate pronunciations explicitly and preserve dictionary punctuation", () => {
  assert.equal(line("’Tis read read(2) A.M."), "/tɪz/ /ɹɛd/ /ɹid/ /eɪ/ /ɛm/");
});

test("fail on unknown words, missing vowels, unsupported phones and duplicate records", () => {
  assert.throws(() => line("read(3)"), /Unknown pronunciation/);
  assert.throws(() => line("silent missing"), /missing/);
  assert.throws(() => line("sh"), /no sung vowel/);
  assert.throws(() => line("..."), /lyrics/);
  assert.throws(() => parseDictionary(""), /dictionary/);
  assert.throws(() => parseDictionary("why W AY"), /Invalid/);
  assert.throws(() => parseDictionary("bad B AE1 XX"), /Invalid/);
  assert.throws(() => parseDictionary("a AH0\nA EY1"), /Duplicate/);
});

test("CLI emits JSON for a local dictionary and no partial output on failure", () => {
  const run = (lyrics) =>
    spawnSync(
      process.execPath,
      [
        fileURLToPath(new URL("../tools/english.mjs", import.meta.url)),
        "--json",
        "-",
        lyrics,
      ],
      { input: fixture, encoding: "utf8" },
    );
  const ok = run("Silent night");
  assert.equal(ok.status, 0, ok.stderr);
  assert.deepEqual(
    JSON.parse(ok.stdout),
    pronounce("silent night", dictionary),
  );
  const bad = run("night unknown");
  assert.equal(bad.status, 1);
  assert.match(bad.stderr, /unknown/);
  assert.equal(bad.stdout, "");
});
