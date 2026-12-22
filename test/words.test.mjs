import assert from "node:assert/strict";
import test from "node:test";
import { parseDictionary, tokenize } from "../english.mjs";
import { syllable } from "../plan.mjs";

function check(parts) {
  for (const part of parts) {
    if (part.pause) continue;
    assert.ok(part.word);
    assert.ok([0, 1, 2].includes(part.stress));
    assert.doesNotThrow(() => syllable(part.ipa));
  }
}

test("the starter phrases resolve without spelling guesses or a dictionary", () => {
  const examples = [
    "Hello, world! This is Voxel. Can you hear me?",
    "The sun is shining. Where are you going?",
    "Bring that last light home.",
    "Are you coming home?",
    "Every voice can speak and sing.",
    "Good morning. How are you today?",
  ];
  for (const text of examples) {
    const parts = tokenize(text);
    check(parts);
    assert.ok(
      parts.every((p) => !p.guessed),
      text,
    );
  }
  assert.deepEqual(tokenize("Hello, world!"), [
    { word: "hello", ipa: "hə", stress: 0 },
    { word: "hello", ipa: "loʊ", stress: 1, continuation: true },
    { pause: "," },
    { word: "world", ipa: "wɝld", stress: 1 },
    { pause: "!" },
  ]);
  assert.deepEqual(
    tokenize("Do lent moth").map((p) => p.ipa),
    ["du", "lɛnt", "mɔθ"],
  );
});

test("punctuation stays separate from pronunciation", () => {
  const statement = tokenize("You are coming home.");
  const question = tokenize("You are coming home?");
  assert.deepEqual(statement.slice(0, -1), question.slice(0, -1));
  assert.deepEqual(statement.at(-1), { pause: "." });
  assert.deepEqual(question.at(-1), { pause: "?" });
  assert.deepEqual(
    tokenize("“Hello... How are you?!”").filter((p) => p.pause),
    [{ pause: "." }, { pause: "?" }],
  );
  assert.deepEqual(tokenize("It’s you"), tokenize("it's you"));
});

test("prefer supplied pronunciations, preserve numbered choices and validate direct IPA", () => {
  const dict = parseDictionary(
    "read R IY1 D\nread(2) R EH1 D\nunder AH1 N D ER0",
  );
  const parts = tokenize("Read READ(2) /ˌɹid/ under", dict);
  check(parts);
  assert.deepEqual(
    parts.map((p) => p.ipa),
    ["ɹid", "ɹɛd", "ˌɹid", "ʌn", "dɚ"],
  );
  assert.deepEqual(
    parts.map((p) => p.stress),
    [1, 1, 2, 1, 0],
  );
  assert.throws(() => tokenize("read(3)", dict), /Unknown pronunciation/);
  assert.throws(() => tokenize("/həloʊ/"), /IPA/);
});

test("whole numbers 0 to 99 use words from the starter lexicon", () => {
  assert.deepEqual(
    tokenize("0 11 42 90 99"),
    tokenize("zero eleven forty two ninety ninety nine"),
  );
  for (let n = 0; n < 100; n++) {
    const parts = tokenize(String(n));
    check(parts);
    assert.ok(parts.every((p) => !p.guessed));
  }
});

test("unknown spellings flag every guess and unsupported input fails", () => {
  const guesses = tokenize("Flamingo, kite and snail").filter((p) => p.guessed);
  check(guesses);
  assert.equal(guesses.filter((p) => p.word === "flamingo").length, 3);
  assert.deepEqual(
    guesses.slice(-2).map((p) => p.ipa),
    ["kaɪt", "sneɪl"],
  );
  for (const input of [
    null,
    "",
    "...",
    "🙂",
    "café",
    "123",
    "1.5",
    "$9",
    "5pm",
    "///",
    "shh",
  ])
    assert.throws(() => tokenize(input), Error, String(input));
});
