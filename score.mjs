import { applyAccent } from "./accents.mjs";

// Each key fits one sung syllable. Split longer words across notes, or
// supply the pronunciation directly to change a vowel without a new preset.
export const words = Object.freeze({
  si: "saɪ",
  lent: "lənt",
  night: "naɪt",
  ho: "hoʊ",
  ly: "li",
  all: "ɔl",
  is: "ɪz",
  calm: "kɑm",
  bright: "bɹaɪt",
  round: "ɹaʊnd",
  yon: "jɑn",
  vir: "vɝ",
  gin: "dʒɪn",
  moth: "mʌð",
  er: "ɚ",
  and: "ænd",
  child: "tʃaɪld",
  in: "ɪn",
  fant: "fənt",
  so: "soʊ",
  ten: "tɛn",
  der: "dɚ",
  mild: "maɪld",
  sleep: "slip",
  heav: "hɛv",
  en: "ən",
  peace: "pis",

  a: "ə",
  an: "ən",
  the: "ðə",
  to: "tu",
  of: "əv",
  on: "ɑn",
  this: "ðɪs",
  that: "ðæt",
  at: "æt",
  for: "fɔɹ",
  with: "wɪð",
  i: "aɪ",
  we: "wi",
  me: "mi",
  my: "maɪ",
  you: "ju",
  your: "jɔɹ",
  he: "hi",
  she: "ʃi",
  it: "ɪt",
  us: "ʌs",
  they: "ðeɪ",
  are: "ɑɹ",
  be: "bi",
  can: "kæn",
  will: "wɪl",
  let: "lɛt",
  go: "ɡoʊ",
  come: "kʌm",
  stay: "steɪ",
  find: "faɪnd",
  know: "noʊ",
  say: "seɪ",
  see: "si",
  hear: "hɪɹ",
  hold: "hoʊld",
  take: "teɪk",
  make: "meɪk",
  sing: "sɪŋ",
  song: "sɔŋ",
  voice: "vɔɪs",
  bell: "bɛl",
  bells: "bɛlz",
  ring: "ɹɪŋ",
  sound: "saʊnd",
  joy: "dʒɔɪ",
  world: "wɝld",
  earth: "ɝθ",
  love: "lʌv",
  heart: "hɑɹt",
  breath: "bɹɛθ",
  breathe: "bɹið",
  soft: "sɔft",
  sweet: "swit",
  dream: "dɹim",
  free: "fɹi",
  blue: "blu",
  light: "laɪt",
  home: "hoʊm",
  shine: "ʃaɪn",
  day: "deɪ",
  sun: "sʌn",
  moon: "mun",
  star: "stɑɹ",
  stars: "stɑɹz",
  sky: "skaɪ",
  snow: "snoʊ",
  wind: "wɪnd",
  sea: "si",
  rain: "ɹeɪn",
  dawn: "dɔn",
  time: "taɪm",

  ah: "ɑ",
  eh: "ɛ",
  ee: "i",
  oh: "oʊ",
  oo: "u",
  ooh: "u",
  aw: "ɔ",
  uh: "ʌ",
  la: "lɑ",
  ma: "mɑ",
  na: "nɑ",
  ha: "hɑ",
  ta: "tɑ",
  do: "doʊ",
  re: "ɹeɪ",
  mi: "mi",
  fa: "fɑ",
  sol: "soʊl",
  ti: "ti",
});

function addNote(line, midi, seconds, ipa) {
  if (!Number.isInteger(midi) || midi < 36 || midi > 84)
    throw Error("Use a pitch from C2 through C6.");
  if (!Number.isFinite(seconds) || seconds < 0.04 || seconds > 12)
    throw Error("Each note must last between 0.04 and 12 seconds.");
  if (typeof ipa !== "string" || !ipa.trim())
    throw Error("Give each note a syllable.");
  if (ipa === "-" && (!line.length || line.at(-1)[0] === null))
    throw Error("A hold needs a preceding note without a rest.");
  line.push([midi, seconds, ipa]);
}

function addRest(line, seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0 || seconds > 600)
    throw Error("Use a positive rest of at most 600 seconds.");
  line.push([null, seconds, ""]);
}

function pronounce(token) {
  if (token === "-") return token;
  if (/^\/[^/]+\/$/u.test(token)) return token.slice(1, -1);
  const key = token.toLowerCase();
  if (Object.hasOwn(words, key)) return words[key];
  throw Error(
    `Unknown syllable “${token}”. Split the word across notes or write IPA like /saɪ/.`,
  );
}

const pitch = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const accidental = { "#": 1, "": 0, b: -1 };
const weak = new Set("a an and at in is it of on us".split(" "));

// @76 F4:1.5 si G4:0.5 - F4 lent D4:3 night R:1
export function parseScore(text, { accent = "default" } = {}) {
  if (typeof text !== "string") throw TypeError("Provide a score as text.");
  const tokens = text.trim().split(/\s+/u);
  const line = [];
  const lyrics = [];
  let bpm = 90;
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    if (token === "|" || token === "") continue;
    if (token.startsWith("@")) {
      bpm = Number(token.slice(1));
      if (!/^@\d+(?:\.\d+)?$/.test(token) || bpm < 20 || bpm > 300)
        throw Error("Use a tempo between @20 and @300 beats per minute.");
      continue;
    }
    const note = /^(?:R|([A-G])([#b]?)(\d))(?::(\d+|\d*\.\d+))?$/.exec(token);
    if (!note)
      throw Error(`Expected a pitch or rest like C4:2 or R. Found “${token}”.`);
    const [, letter, sign, octave, beats = "1"] = note;
    const seconds = (Number(beats) * 60) / bpm;
    if (!letter) {
      addRest(line, seconds);
      if (accent !== "default") lyrics.push({ pause: true });
      continue;
    }
    const midi = (Number(octave) + 1) * 12 + pitch[letter] + accidental[sign];
    if (++i >= tokens.length) throw Error(`Add a syllable after ${token}.`);
    const ipa = pronounce(tokens[i]);
    addNote(line, midi, seconds, ipa);
    if (accent !== "default" && ipa !== "-") {
      const word = tokens[i].toLowerCase();
      lyrics.push({
        index: line.length - 1,
        word,
        ipa,
        stress: weak.has(word) ? 0 : 1,
      });
    }
  }
  if (!line.some(([midi]) => midi !== null))
    throw Error("Write at least one sung note.");
  for (const token of applyAccent(lyrics, accent))
    if (!token.pause) line[token.index][2] = token.ipa;
  return line;
}

// npc.ing/xmas stores absolute starts and durations rounded independently
// to 10 µs. Resolve rounding against the next onset so a hold stays connected.
export function fromAlbum(score, part = 0) {
  if (!Number.isInteger(part) || part < 0 || part > 3)
    throw Error("Choose a part from 0 (soprano) through 3 (bass).");
  if (!Array.isArray(score?.phrases) || !score.phrases.length)
    throw Error("Expected an album score with phrases.");
  const line = [];
  let end = 0;
  function align(time) {
    const gap = time - end;
    if (!Number.isFinite(time) || time < 0 || gap < -0.00002)
      throw Error("Use nonnegative, ordered note times without overlaps.");
    if (line.length && Math.abs(gap) <= 0.00002) {
      const adjusted = Number((line.at(-1)[1] + gap).toFixed(9));
      if (adjusted < 0.04 || adjusted > 12)
        throw Error("Aligned note falls outside the 0.04 to 12 second range.");
      line.at(-1)[1] = adjusted;
    } else if (gap > 0) addRest(line, gap);
  }
  for (const phrase of score.phrases) {
    if (!Array.isArray(phrase?.notes) || !phrase.notes.length)
      throw Error("Expected a phrase with notes.");
    for (const note of phrase.notes) {
      if (!Array.isArray(note)) throw Error("Expected an album note array.");
      const [start, seconds] = note;
      align(start);
      addNote(line, note[2 + part], seconds, note[6]);
      end = start + seconds;
    }
  }
  if (score.duration !== undefined) align(score.duration);
  return line;
}
