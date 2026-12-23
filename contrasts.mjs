import { speech } from "./speech.mjs";

// Both the listening page and the recognizer comparison use these readings.
export const corePairs = [
  [["ship", "ʃɪp"], ["sheep", "ʃip"]],
  [["bit", "bɪt"], ["bet", "bɛt"]],
  [["full", "fʊl"], ["fool", "ful"]],
  [["cap", "kæp"], ["cup", "kʌp"]],
  [["chin", "tʃɪn"], ["shin", "ʃɪn"]],
  [["light", "laɪt"], ["right", "ɹaɪt"]],
  [["fan", "fæn"], ["van", "væn"]],
  [["thin", "θɪn"], ["sin", "sɪn"]],
  [["cap", "kæp"], ["cab", "kæb"]],
  [["sin", "sɪn"], ["sing", "sɪŋ"]],
  [["rice", "ɹaɪs"], ["rise", "ɹaɪz"]],
  [["bat", "bæt"], ["pat", "pæt"]],
];

// Isolated IPA probes. Keep the length mark on both sides of each long vowel.
const gestures = [
  ["ɾɑ", "dɑ"], ["ɑɾ", "ɑt"],
  ["ʔɑ", "ɑ"], ["ɑʔ", "ɑ"],
  ["ɜː", "ɝː"], ["ɜː", "ɛː"],
  ["n̩", "ən"], ["m̩", "əm"], ["l̩", "əl"], ["ŋ̍", "əŋ"],
  ["ɑ̃", "ɑ"], ["ĩ", "i"],
].map((pair) => pair.map((ipa) => ["/" + ipa + "/", ipa]));

function validateVoice({ mode, filter, pitch }) {
  if (mode !== "speech" && mode !== "singing") throw Error("Choose a voice.");
  if (mode === "singing" && ![60, 67].includes(pitch))
    throw Error("Choose C4 or G4.");
  if (
    filter !== "dry" &&
    filter !== "speech" &&
    !(mode === "singing" && filter === "sung")
  )
    throw Error("Choose a filter for this voice.");
}

export function stimulus(ipa, settings) {
  validateVoice(settings);
  const { mode, filter, pitch } = settings;
  if (mode === "speech") {
    const filtered = filter === "speech";
    const { line } = speech("/" + ipa + "/");
    return [line, { detail: Number(filtered) }, filtered];
  }
  const contour = filter === "sung" ? "sung" : filter === "speech";
  return [[[pitch, 0.75, ipa]], { detail: 0 }, contour];
}

// A seed fixes the contrast order, choice positions, and target sides.
// Keep the synthesizer seed independent so voices get the same excitation.
export function trials(set, seed) {
  if (set !== "core" && set !== "gestures") throw Error("Choose a sound set.");
  if (!Number.isInteger(seed) || seed < 1 || seed > 999999)
    throw Error("Use a whole seed from 1 to 999999.");
  let state = seed;
  function shuffle(items) {
    const result = [...items];
    for (let i = result.length - 1; i > 0; i--) {
      state = (state * 48271) % 2147483647;
      const j = Math.floor((state / 2147483647) * (i + 1));
      [result[i], result[j]] = [result[j], result[i]];
    }
    return result;
  }
  const pairs = set === "core" ? corePairs : gestures;
  const sides = shuffle(pairs.map((_, i) => i % 2));
  return shuffle(pairs).map((pair, i) => ({
    contrast: pair.map(([label]) => label).join(" · "),
    choices: shuffle(pair),
    target: sides[i],
  }));
}

// Recreate the answer key rather than accepting scores or arbitrary fields.
export function result(settings, responses) {
  validateVoice(settings);
  const { mode, filter, pitch, set, seed } = settings;
  const items = trials(set, seed);
  if (!Array.isArray(responses) || responses.length !== items.length)
    throw Error("Finish all pairs before scoring.");
  const answers = items.map((trial, i) => {
    const { choice, replays } = responses[i] ?? {};
    if (
      ![0, 1].includes(choice) ||
      !Number.isSafeInteger(replays) ||
      replays < 0
    )
      throw Error("Expected a choice and replay count for each pair.");
    return { ...trial, choice, replays, correct: choice === trial.target };
  });
  return {
    mode,
    filter,
    pitch: mode === "singing" ? pitch : null,
    set,
    seed,
    correct: answers.filter((a) => a.correct).length,
    answers,
  };
}
