// Optional score preparation. The singer never opens a dictionary.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const consonants = {
  B: "b",
  CH: "tʃ",
  D: "d",
  DH: "ð",
  F: "f",
  G: "ɡ",
  HH: "h",
  JH: "dʒ",
  K: "k",
  L: "l",
  M: "m",
  N: "n",
  NG: "ŋ",
  P: "p",
  R: "ɹ",
  S: "s",
  SH: "ʃ",
  T: "t",
  TH: "θ",
  V: "v",
  W: "w",
  Y: "j",
  Z: "z",
  ZH: "ʒ",
};
const vowels = {
  AA: "ɑ",
  AE: "æ",
  AH: "ʌ",
  AO: "ɔ",
  AW: "aʊ",
  AY: "aɪ",
  EH: "ɛ",
  ER: "ɝ",
  EY: "eɪ",
  IH: "ɪ",
  IY: "i",
  OW: "oʊ",
  OY: "ɔɪ",
  UH: "ʊ",
  UW: "u",
};
const ipa = new Map(Object.entries(consonants));
for (const [phone, sound] of Object.entries(vowels)) {
  for (let i = 0; i <= 2; i++) ipa.set(phone + i, sound);
}
ipa.set("AH0", "ə");
ipa.set("ER0", "ɚ");

// CMUdict numbers alternatives starting at (2). Keep that suffix as part
// of the key so the author controls words like “read” and “read(2)”.
export function parseDictionary(text) {
  const dictionary = new Map();
  for (const raw of text.split("\n")) {
    const line = raw.split("#", 1)[0].trim();
    if (!line || line.startsWith(";;;")) continue;
    const [name, ...phones] = line.split(/\s+/);
    const key = name.toLowerCase();
    if (dictionary.has(key)) throw Error(`Duplicate pronunciation for ${key}.`);
    if (!phones.length || !phones.every((phone) => ipa.has(phone)))
      throw Error(
        `Invalid CMUdict phones for ${key}. Use ARPAbet with stress on every vowel.`,
      );
    dictionary.set(key, phones);
  }
  if (!dictionary.size)
    throw Error("Provide a CMUdict pronunciation dictionary.");
  return dictionary;
}

// Heuristic syllable boundaries for singing. Keep /ŋ/ in the coda and
// preserve a consonant after a stressed short vowel, as in “heav-en”.
const clusters = new Set([
  "bl",
  "bɹ",
  "bj",
  "dɹ",
  "dw",
  "dj",
  "fl",
  "fɹ",
  "fj",
  "ɡl",
  "ɡɹ",
  "ɡw",
  "ɡj",
  "hj",
  "kl",
  "kɹ",
  "kw",
  "kj",
  "lj",
  "mj",
  "nj",
  "pl",
  "pɹ",
  "pj",
  "ɹj",
  "sk",
  "sl",
  "sm",
  "sn",
  "sp",
  "st",
  "sw",
  "ʃɹ",
  "tɹ",
  "tw",
  "tj",
  "θɹ",
  "θw",
  "vj",
  "skɹ",
  "skw",
  "skj",
  "spl",
  "spɹ",
  "spj",
  "stɹ",
  "stj",
]);
const sounds = (phones) => phones.map((phone) => ipa.get(phone)).join("");

function splitWord(word, phones) {
  if (!phones)
    throw Error(
      `Unknown pronunciation “${word}”. Add an entry or write IPA in the score.`,
    );
  const nuclei = [];
  for (const [i, phone] of phones.entries()) {
    if (/[012]$/.test(phone)) nuclei.push(i);
  }
  if (!nuclei.length)
    throw Error(`“${word}” has no sung vowel. Write a syllable with a vowel.`);
  let start = 0;
  return nuclei.map((index, n) => {
    const next = nuclei[n + 1];
    let end = phones.length;
    if (next !== undefined) {
      const closed = /^(AE|AH|EH|IH|UH)[12]$/.test(phones[index]);
      const first = index + (closed ? 2 : 1);
      end = next;
      for (let i = Math.max(first, next - 3); i < next; i++) {
        if (
          next - i === 1
            ? phones[i] !== "NG"
            : clusters.has(sounds(phones.slice(i, next)))
        ) {
          end = i;
          break;
        }
      }
    }
    const syllable = {
      word,
      ipa: sounds(phones.slice(start, end)),
      stress: Number(phones[index].at(-1)),
    };
    start = end;
    return syllable;
  });
}

export function pronounce(lyrics, dictionary) {
  const words = lyrics
    .toLowerCase()
    .replaceAll("’", "'")
    .split(/[\s,!?;:“”"]+/u)
    .map((word) => (dictionary.has(word) ? word : word.replace(/[.…]+$/u, "")))
    .filter(Boolean);
  if (!words.length) throw Error("Provide English lyrics.");
  return words.flatMap((word) => splitWord(word, dictionary.get(word)));
}

export function tokens(syllables) {
  return syllables.map(({ ipa }) => `/${ipa}/`).join(" ");
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  try {
    const args = process.argv.slice(2);
    const json = args[0] === "--json";
    if (json) args.shift();
    const [path, ...lyrics] = args;
    if (!path || !lyrics.length)
      throw Error(
        'Usage: node tools/english.mjs [--json] cmudict.dict "Silent night"',
      );
    const dictionary = parseDictionary(
      readFileSync(path === "-" ? 0 : path, "utf8"),
    );
    const syllables = pronounce(lyrics.join(" "), dictionary);
    console.log(json ? JSON.stringify(syllables) : tokens(syllables));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
