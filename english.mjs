import { syllable } from "./plan.mjs";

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

// Small hand-written American English lexicon. Spaces separate syllables.
// Unmarked syllables have primary stress. 0 is unstressed and 2 secondary.
// Speech has different readings for some score labels, e.g. “do” and “lent”.
const starter = {
  a: "ə0", an: "ən0", the: "ðə0", and: "ənd0", but: "bət0", or: "ɔɹ0",
  of: "əv0", for: "fɚ0", with: "wɪð0", from: "fɹəm0", to: "tə0",
  in: "ɪn0", on: "ɑn0", at: "æt0", as: "æz0", by: "baɪ0", out: "aʊt",
  if: "ɪf0", so: "soʊ", then: "ðɛn", this: "ðɪs", that: "ðæt",
  these: "ðiz", those: "ðoʊz", there: "ðɛɹ", here: "hɪɹ",
  i: "aɪ0", me: "mi0", my: "maɪ0", we: "wi0", us: "ʌs0", our: "ɑɹ0",
  he: "hi0", she: "ʃi0", it: "ɪt0", her: "hɚ0", his: "hɪz0", him: "hɪm0",
  you: "ju0", your: "jɔɹ0", they: "ðeɪ0", them: "ðəm0", their: "ðɛɹ0",
  who: "hu", how: "haʊ", what: "wʌt", where: "wɛɹ", when: "wɛn", why: "waɪ",
  which: "wɪtʃ", am: "æm0", is: "ɪz0", are: "ɑɹ0", was: "wəz0", were: "wɚ0",
  have: "hæv0", has: "hæz0", had: "hæd0", do: "du0", does: "dʌz0", did: "dɪd0",
  be: "bi0", been: "bɪn0", can: "kæn0", could: "kʊd0", will: "wɪl0",
  should: "ʃʊd0", would: "wʊd0", not: "nɑt", "i'm": "aɪm0", "i'll": "aɪl0",
  "it's": "ɪts0", "you're": "jʊɹ0", "we're": "wɪɹ0", "let's": "lɛts",
  "what's": "wʌts", "don't": "doʊnt", "can't": "kænt", "isn't": "ɪz ənt0",
  "that's": "ðæts", "'tis": "tɪz0",

  hello: "hə0 loʊ", hi: "haɪ", hey: "heɪ", oh: "oʊ", yes: "jɛs", no: "noʊ",
  good: "ɡʊd", morning: "mɔɹ nɪŋ0", afternoon: "æf2 tɚ0 nun", evening: "iv nɪŋ0",
  today: "tə0 deɪ", tomorrow: "tə0 mɑ ɹoʊ0", "tomorrow's": "tə0 mɑ ɹoʊz0",
  now: "naʊ", again: "ə0 ɡɛn", welcome: "wɛl kəm0", please: "pliz",
  thank: "θæŋk", thanks: "θæŋks", goodbye: "ɡʊd0 baɪ", friend: "fɹɛnd",
  name: "neɪm", voxel: "vɑk səl0", world: "wɝld", earth: "ɝθ",
  day: "deɪ", night: "naɪt", moon: "mun", sky: "skaɪ", blue: "blu",
  sun: "sʌn", shine: "ʃaɪn", shining: "ʃaɪ nɪŋ0", light: "laɪt",
  home: "hoʊm", time: "taɪm", first: "fɝst", last: "læst", all: "ɔl",
  every: "ɛv ɹi0", little: "lɪt əl0", beautiful: "bju tə0 fəl0",
  very: "vɛ ɹi0", happy: "hæ pi0", new: "nu", love: "lʌv", like: "laɪk",
  quick: "kwɪk", brown: "bɹaʊn", fox: "fɑks", jumps: "dʒʌmps",
  over: "oʊ vɚ0", lazy: "leɪ zi0", dog: "dɔɡ",
  bring: "bɹɪŋ", sing: "sɪŋ", singing: "sɪŋ ɪŋ0", song: "sɔŋ",
  hear: "hɪɹ", listen: "lɪs ən0", voice: "vɔɪs", voices: "vɔɪ sɪz0",
  sound: "saʊnd", sounds: "saʊndz", speak: "spik", speech: "spitʃ",
  speaking: "spi kɪŋ0", say: "seɪ", says: "sɛz", said: "sɛd",
  word: "wɝd", words: "wɝdz", text: "tɛkst", english: "ɪŋ ɡlɪʃ0",
  music: "mju zɪk0", test: "tɛst", testing: "tɛst ɪŋ0",
  come: "kʌm", coming: "kʌm ɪŋ0", go: "ɡoʊ", going: "ɡoʊ ɪŋ0",
  take: "teɪk", make: "meɪk", see: "si", know: "noʊ", want: "wɑnt",
  read: "ɹɛd", "read(2)": "ɹid", wind: "wɪnd", "wind(2)": "waɪnd",
  lent: "lɛnt", moth: "mɔθ", mother: "mʌð ɚ0", silent: "saɪ lənt0",
  holy: "hoʊ li0", bright: "bɹaɪt", calm: "kɑm", sleep: "slip", peace: "pis",

  "there's": "ðɛɹz0", "they're": "ðɛɹ0", than: "ðən0", some: "səm0",
  too: "tu", let: "lɛt", about: "ə0 baʊt", any: "ɛ ni0", anyone: "ɛ ni0 wʌn2",
  everyone: "ɛv ɹi0 wʌn2", somebody: "sʌm bɑ2 di0", something: "sʌm θɪŋ0",
  else: "ɛls", another: "ə0 nʌð ɚ0", own: "oʊn", mine: "maɪn",
  after: "æf tɚ0", before: "bɪ0 fɔɹ", instead: "ɪn0 stɛd", enough: "ɪ0 nʌf",
  usually: "ju ʒu0 ə0 li0", almost: "ɔl moʊst2", just: "dʒʌst", much: "mʌtʃ",

  dream: "dɹim", ocean: "oʊ ʃən0", tea: "ti", coffee: "kɔ fi0", fresh: "fɹɛʃ",
  milk: "mɪlk", fridge: "fɹɪdʒ", breakfast: "bɹɛk fəst0", slice: "slaɪs",
  toast: "toʊst", pass: "pæs", orange: "ɔɹ ɪndʒ0", juice: "dʒus",
  leave: "liv", glasses: "ɡlæs ɪz0", table: "teɪ bəl0", phone: "foʊn",
  minutes: "mɪn ɪts0", forget: "fɚ0 ɡɛt", lunch: "lʌntʃ", bus: "bʌs",
  goes: "ɡoʊz", downtown: "daʊn2 taʊn", train: "tɹeɪn", leaves: "livz",
  right: "ɹaɪt", platform: "plæt fɔɹm2", next: "nɛkst", stop: "stɑp",
  central: "sɛn tɹəl0", park: "pɑɹk", nice: "naɪs", weekend: "wik ɛnd2",
  took: "tʊk", kids: "kɪdz", beach: "bitʃ", sister: "sɪs tɚ0", taught: "tɔt",
  swim: "swɪm", water: "wɔ tɚ0", cold: "koʊld", felt: "fɛlt", great: "ɡɹeɪt",
  came: "keɪm", fun: "fʌn", keeps: "kips", cutting: "kʌt ɪŋ0", try: "tɹaɪ",
  different: "dɪf ɹənt0", room: "ɹum", better: "bɛt ɚ0", slower: "sloʊ ɚ0",
  spell: "spɛl", taking: "teɪ kɪŋ0", call: "kɔl", sent: "sɛnt",
  message: "mɛs ɪdʒ0", check: "tʃɛk", address: "æd ɹɛs2", package: "pæk ɪdʒ0",
  get: "ɡɛt", noon: "nun", door: "dɔɹ", open: "oʊ pən0", sign: "saɪn",
  front: "fɹʌnt", porch: "pɔɹtʃ", noise: "nɔɪz", upstairs: "ʌp2 stɛɹz",
  neighbors: "neɪ bɚz0", playing: "pleɪ ɪŋ0", sings: "sɪŋz", plays: "pleɪz",
  guitar: "ɡɪ0 tɑɹ", writes: "ɹaɪts", songs: "sɔŋz", show: "ʃoʊ",
  tonight: "tə0 naɪt", join: "dʒɔɪn", need: "nid", bigger: "bɪɡ ɚ0",
  box: "bɑks", move: "muv", chair: "tʃɛɹ", measure: "mɛʒ ɚ0", space: "speɪs",
  mind: "maɪnd", fingers: "fɪŋ ɡɚz0", stairs: "stɛɹz", feels: "filz",
  lighter: "laɪ tɚ0", thought: "θɔt", change: "tʃeɪndʒ", lights: "laɪts",
  think: "θɪŋk", looks: "lʊks", dinner: "dɪn ɚ0", soup: "sup", bread: "bɹɛd",
  left: "lɛft", order: "ɔɹ dɚ0", pizza: "pit sə0", mushrooms: "mʌʃ ɹumz2",
  save: "seɪv", piece: "pis", watch: "wɑtʃ", movie: "mu vi0", kettle: "kɛt əl0",
  whistling: "wɪs lɪŋ0", lock: "lɑk", garage: "ɡə0 ɹɑʒ", meeting: "mi tɪŋ0",
  outside: "aʊt2 saɪd", museum: "mju0 zi əm0", cushion: "kʊ ʃən0", wet: "wɛt",
  put: "pʊt", towels: "taʊ əlz0", balcony: "bæl kə0 ni0", borrow: "bɑ ɹoʊ0",
  bicycle: "baɪ sɪ0 kəl0", broke: "bɹoʊk", kitchen: "kɪtʃ ən0", window: "wɪn doʊ0",
  battery: "bæt ɚ0 i0", empty: "ɛmp ti0", happened: "hæ pənd0", umbrella: "ʌm0 bɹɛ lə0",
  fixed: "fɪkst", elevator: "ɛ lə0 veɪ2 tɚ0", missed: "mɪst", "daughter's": "dɔ tɚz0",
  birthday: "bɝθ deɪ2", puppy: "pʌ pi0", sneezed: "snizd",

  zero: "zɪ ɹoʊ0", one: "wʌn", two: "tu", three: "θɹi", four: "fɔɹ",
  five: "faɪv", six: "sɪks", seven: "sɛv ən0", eight: "eɪt", nine: "naɪn",
  ten: "tɛn", eleven: "ɪ0 lɛv ən0", twelve: "twɛlv", thirteen: "θɝ2 tin",
  fourteen: "fɔɹ2 tin", fifteen: "fɪf2 tin", sixteen: "sɪks2 tin",
  seventeen: "sɛv2 ən0 tin", eighteen: "eɪ2 tin", nineteen: "naɪn2 tin",
  twenty: "twɛn ti0", thirty: "θɝ ti0", forty: "fɔɹ ti0", fifty: "fɪf ti0",
  sixty: "sɪks ti0", seventy: "sɛv ən0 ti0", eighty: "eɪ ti0", ninety: "naɪn ti0",
};

const units = ("zero one two three four five six seven eight nine ten eleven twelve " +
  "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split(" ");
const tens = "twenty thirty forty fifty sixty seventy eighty ninety".split(" ");

function numberWords(text) {
  if (!/^(?:0|[1-9][0-9]?)$/.test(text))
    throw Error("Use whole numbers from 0 through 99 or spell them out.");
  const n = Number(text);
  if (n < 20) return [units[n]];
  const prefix = tens[Math.floor(n / 10) - 2];
  return n % 10 ? [prefix, units[n % 10]] : [prefix];
}

// Unlisted spellings get a first approximation, marked for correction in
// the editor. Reuse CMUdict's phone conversion and syllable boundaries.
const spellings = {
  tion: "SH AH0 N", igh: "AY", tch: "CH", dge: "JH", qu: "K W",
  ph: "F", ck: "K", ch: "CH", sh: "SH", th: "TH", ng: "NG", wh: "W",
  ai: "EY", ay: "EY", ee: "IY", ea: "IY", oa: "OW", oo: "UW", ou: "AW",
  ow: "AW", oi: "OY", oy: "OY", au: "AO", aw: "AO", ew: "UW",
  ar: "AA R", or: "AO R", er: "ER", ir: "ER", ur: "ER",
  a: "AE", b: "B", c: "K", d: "D", e: "EH", f: "F", g: "G", h: "HH",
  i: "IH", j: "JH", k: "K", l: "L", m: "M", n: "N", o: "AA", p: "P",
  q: "K", r: "R", s: "S", t: "T", u: "AH", v: "V", w: "W", x: "K S",
  y: "Y", z: "Z",
};
const longVowels = { a: "EY", e: "IY", i: "AY", o: "OW", u: "UW" };

function guess(word) {
  if (word.length > 64)
    throw Error("Split long words into syllables or provide a pronunciation.");
  let rest = word.replaceAll("'", "").replace(/^(kn|wr)/, (s) => s[1]);
  const phones = [];
  let stressed = false;
  while (rest) {
    const [letter] = rest;
    let size = 1;
    let code;
    if (/^[aeiou][^aeiouwxy]es?$/.test(rest)) {
      code = longVowels[letter];
      // Keep the soft sound of c or g when dropping the final e.
      const ending = { c: "s", g: "j" }[rest[1]] ?? rest[1];
      rest = letter + ending + rest.slice(3);
    } else if (/^[cg][eiy]/.test(rest)) {
      code = letter === "c" ? "S" : "JH";
    } else if (letter === "y" && phones.length) {
      code = stressed ? "IY" : "AY";
    } else {
      size = Math.min(4, rest.length);
      while (size > 1 && !Object.hasOwn(spellings, rest.slice(0, size))) size--;
      code = spellings[rest.slice(0, size)];
      if (size === 1 && rest[1] === letter && !/[aeiou]/.test(letter)) size++;
    }
    rest = rest.slice(size);
    for (const phone of code.split(" ")) {
      if (Object.hasOwn(vowels, phone)) {
        phones.push(phone + (stressed ? "0" : "1"));
        stressed = true;
      } else phones.push(phone);
    }
  }
  return splitWord(word, phones).map((part) => ({ ...part, guessed: true }));
}

function lookup(word, dictionary) {
  if (dictionary?.has(word)) return splitWord(word, dictionary.get(word));
  if (word.startsWith("'") && !Object.hasOwn(starter, word)) return lookup(word.slice(1), dictionary);
  if (Object.hasOwn(starter, word)) {
    return starter[word].split(" ").map((part) => ({
      word, ipa: part.replace(/[02]$/, ""), stress: Number(part.match(/[02]$/)?.[0] ?? 1),
    }));
  }
  if (word.endsWith(")"))
    throw Error(`Unknown pronunciation “${word}”. Check the dictionary variant or write IPA.`);
  return guess(word);
}

const lexeme = /\/[^/\s]+\/|'?[a-z]+(?:['-][a-z]+)*(?:\(\d+\))?|\d+|[^\s]/gu;
const pauses = { ",": ",", ";": ",", ":": ",", "—": ",", "–": ",", "…": ".", ".": ".", "?": "?", "!": "!" };

// Dots mark syllable boundaries inside one word. A stress mark can also
// start the next syllable, as in /həˈloʊ/. Keep /hˈə/ as one syllable.
function explicitWord(word) {
  const text = word.slice(1, -1);
  const marked = /[ˈˌ']/u.test(text);
  const parts = text.split(".").flatMap((part) => {
    const split = part.split(/(?=[ˈˌ'])/u);
    if (split.length < 2) return split;
    try {
      syllable(split[0]);
      return split;
    } catch {
      // A mark inside the first onset belongs to that syllable. Keep
      // subsequent boundaries, e.g. /hˈəˌloʊ/ means /hˈə.ˌloʊ/.
      return [split[0] + split[1], ...split.slice(2)];
    }
  });
  return parts.map((ipa, i) => {
    syllable(ipa);
    const marks = ipa.match(/[ˈˌ']/gu) ?? [];
    if (marks.length > 1)
      throw Error("Use at most one stress mark per IPA syllable.");
    const stress = marks[0] === "ˌ" ? 2 : marked && !marks.length ? 0 : 1;
    const token = { word, ipa, stress };
    if (i) token.continuation = true;
    return token;
  });
}

// This permissive path is for speech. The singing CLI keeps strict
// dictionary lookup so a spelling guess cannot change a note count.
export function tokenize(text, dictionary = null) {
  if (typeof text !== "string") throw TypeError("Provide English text.");
  if (dictionary !== null && !(dictionary instanceof Map))
    throw TypeError("Provide the Map returned by parseDictionary.");
  const source = text.toLowerCase().replace(/[‘’]/g, "'");
  if (/\d[.,:]\d|[a-z]\d|\d[a-z]/.test(source))
    throw Error("Spell out mixed letters and digits, decimals, and times.");
  const result = [];
  function addWord(word) {
    const pieces = dictionary?.has(word) ? [word] : word.split("-");
    for (const piece of pieces) {
      const parts = lookup(piece, dictionary);
      for (const [i, part] of parts.entries()) {
        if (i > 0 && parts[i - 1].word === part.word) part.continuation = true;
        result.push(part);
      }
    }
  }
  for (const [token] of source.matchAll(lexeme)) {
    if (Object.hasOwn(pauses, token)) {
      const pause = pauses[token];
      const last = result.at(-1);
      if (last?.pause) {
        if (pause !== "," && last.pause !== "?") last.pause = pause;
      } else if (last) result.push({ pause });
    } else if (/^[a-z']/.test(token) && token !== "'") {
      addWord(token);
    } else if (/^\d/.test(token)) {
      for (const word of numberWords(token)) addWord(word);
    } else if (token.startsWith("/") && token.length > 2) {
      result.push(...explicitWord(token));
    } else if (!"“”\"'".includes(token)) {
      throw Error(`Unsupported character “${token}”. Use English words or /IPA/ syllables.`);
    }
  }
  if (!result.length) throw Error("Provide at least one English word or /IPA/ syllable.");
  return result;
}
