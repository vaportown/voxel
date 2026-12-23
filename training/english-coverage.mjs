// Count opportunities to learn a context. Dictionary occurrences weight every
// pronunciation once, including numbered variants. They do not measure usage
// in conversation, or whether listeners recognize the resulting sounds.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { parseDictionary, pronounce, tokenize } from "../english.mjs";
import { syllable } from "../plan.mjs";
import { coverage } from "./coverage.mjs";
import { prepare } from "./phones.mjs";

function contacts() {
  const read = (name) =>
    JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
  return [
    ...read("conversation").filter((row) => row.split === "train"),
    ...read("extended"),
    ...coverage(),
  ];
}

const orders = ["phones", "diphones", "triphones"];
const margin = (part) => part.join("").match(/tʃ|dʒ|./gu) ?? [];

// A nucleus counts once, including diphthongs. Joining syllables after
// parsing avoids inventing an affricate across a syllable boundary.
function phoneReader() {
  const cache = new Map();
  return ({ ipa }) => {
    if (!cache.has(ipa)) {
      const { onset, nucleus, coda } = syllable(ipa);
      cache.set(ipa, [...margin(onset), nucleus, ...margin(coda)]);
    }
    return cache.get(ipa);
  };
}

function defaultPronunciation(word, phone) {
  let tokens;
  try {
    tokens = tokenize(word);
  } catch (error) {
    // Unlisted abbreviations like "x" can have a CMUdict pronunciation
    // even when the spelling rules cannot find a vowel.
    if (/has no sung vowel|Split long words/.test(error.message)) return null;
    throw error;
  }
  return {
    guessed: tokens.some((token) => token.guessed),
    phones: tokens.flatMap(phone).join(" "),
  };
}

function tally(entries) {
  const types = { total: 0, seen: 0, atLeast3: 0 };
  const occurrences = { ...types };
  let trainingTypes = 0;
  for (const { trained, count } of entries) {
    if (trained) trainingTypes++;
    if (!count) continue;
    types.total++;
    occurrences.total += count;
    if (trained) {
      types.seen++;
      occurrences.seen += count;
    }
    if (trained >= 3) {
      types.atLeast3++;
      occurrences.atLeast3 += count;
    }
  }
  return { trainingTypes, types, occurrences };
}

// Greedy set cover, one vote per missing context type. An old score is
// always an upper bound. Recheck only the highest bucket, moving candidates
// down on demand. FIFO within each bucket makes ties reproducible.
function plan(buckets, stats, keys) {
  const milestones = {};
  const checkpoints = [];
  let words = 0;
  for (const name of orders) {
    milestones[name] = {};
    for (const unit of ["types", "occurrences"]) {
      const { total, seen } = stats[name][unit];
      milestones[name][unit] = {
        seen,
        total,
        at90: null,
        at95: null,
        at99: null,
        at100: null,
      };
    }
  }
  function update() {
    for (const order of Object.values(milestones)) {
      for (const metric of Object.values(order)) {
        for (const percent of [90, 95, 99, 100]) {
          if (metric.total && metric.seen * 100 >= metric.total * percent)
            metric["at" + percent] ??= words;
        }
      }
    }
  }
  function snapshot() {
    const point = { words };
    for (const name of orders) point[name] = milestones[name].types.seen;
    checkpoints.push(point);
  }
  update();
  snapshot();
  for (let score = buckets.length - 1; score > 0; score--) {
    for (const candidate of buckets[score] ?? []) {
      const gain = candidate.missing.filter((entry) => !entry.added);
      if (!gain.length) continue;
      if (gain.length < score) {
        candidate.missing = gain;
        (buckets[gain.length] ??= []).push(candidate);
        continue;
      }
      for (const entry of gain) {
        entry.added = true;
        const order = milestones[entry.order];
        order.types.seen++;
        order.occurrences.seen += entry.count;
      }
      words++;
      keys.push(candidate.word);
      update();
      if ([10, 32, 100, 250, 500, 1000, 2000, 5000].includes(words)) snapshot();
    }
    buckets[score] = null;
  }
  if (checkpoints.at(-1).words !== words) snapshot();
  return { words, firstWords: keys.slice(0, 32), checkpoints, milestones };
}

// Partial Fisher-Yates shuffle of every selectable pronunciation, including
// those that add nothing. Use xorshift32 and reject the uneven last interval
// before reducing its nonzero outputs to an index.
function randomBaseline(pool, stats, checkpoints, candidates, prefixes) {
  const seed = 0x766f7865;
  let state = seed;
  function draw(n) {
    const limit = Math.floor(0xffffffff / n) * n;
    let value;
    do {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      value = (state >>> 0) - 1;
    } while (value >= limit);
    return value % n;
  }
  // Compare at equal syllable budgets as well as equal word counts.
  // The greedy order often starts with unusually long words.
  const start = () =>
    Object.fromEntries(orders.map((name) => [name, stats[name].types.seen]));
  const counts = start(),
    greedy = start(),
    seen = new Set(),
    selected = new Set();
  let drawn = 0,
    spent = 0,
    limit = 0;
  function add(candidate, set, sums) {
    for (const entry of candidate.missing) {
      if (!set.has(entry)) sums[entry.order]++;
      set.add(entry);
    }
  }
  function next() {
    const i = draw(pool.length);
    const chosen = pool[i];
    pool[i] = pool.at(-1);
    pool.pop();
    return chosen;
  }
  const points = [],
    budgets = [];
  let candidate = pool.length ? next() : null;
  const record = () => {
    if (checkpoints[points.length]?.words === drawn)
      points.push({ words: drawn, ...counts });
  };
  record();
  function consume() {
    add(candidate, seen, counts);
    spent += candidate.syllables;
    drawn++;
    record();
    candidate = pool.length ? next() : null;
  }
  for (const [i, choice] of candidates.entries()) {
    add(choice, selected, greedy);
    limit += choice.syllables;
    if (!prefixes.has(i + 1)) continue;
    while (candidate && spent + candidate.syllables <= limit) consume();
    budgets.push({
      greedy: { words: i + 1, syllables: limit, ...greedy },
      random: { words: drawn, syllables: spent, ...counts },
    });
  }
  while (drawn < checkpoints.at(-1).words) consume();
  return { seed, checkpoints: points, budgets };
}

export function englishCoverage(text, rows = contacts(), { planFile } = {}) {
  const dictionary = parseDictionary(text);
  const phone = phoneReader();
  const contexts = new Map();
  function record(phones, missing = null) {
    for (let i = 0; i < phones.length; i++) {
      let key = "";
      for (let n = 0; n < 3 && i + n < phones.length; n++) {
        key += (n ? " " : "") + phones[i + n];
        let entry = contexts.get(key);
        if (!entry) {
          entry = { order: orders[n], trained: 0, count: 0, added: false };
          contexts.set(key, entry);
        }
        if (missing === null) entry.trained++;
        else {
          entry.count++;
          if (!entry.trained) missing.add(entry);
        }
      }
    }
  }

  const training = { lines: rows.length, words: 0, syllables: 0 };
  for (const row of rows) {
    const { tokens } = prepare(row);
    training.syllables += tokens.length;
    let word = [];
    for (const token of tokens) {
      if (!token.continuation) {
        if (word.length) record(word);
        training.words++;
        word = [];
      }
      word.push(...phone(token));
    }
    record(word);
  }

  const builtIn = {
    eligibleHeadwords: 0,
    withoutGuess: 0,
    matchingAnyVariant: 0,
  };
  const unaided = {
    eligibleHeadwords: 0,
    guessed: 0,
    rejected: 0,
    guessedMatchingAnyVariant: 0,
    matchingAnyVariant: 0,
    matchRate: null,
  };
  const pronunciations = new Map();
  const buckets = [];
  const pool = [];
  let skippedNoVowel = 0;
  // An alias lets the normal CMUdict converter handle even spellings that
  // contain punctuation. Only single English lexemes can enter the plan.
  const alias = new Map();
  for (const [word, codes] of dictionary) {
    if (!codes.some((code) => /[012]$/.test(code))) {
      skippedNoVowel++;
      continue;
    }
    alias.set("entry", codes);
    const parts = pronounce("entry", alias);
    const phones = parts.flatMap(phone);
    const missing = new Set();
    record(phones, missing);
    const base = word.replace(/\(\d+\)$/, "");
    if (!/^'?[a-z]+(?:['-][a-z]+)*$/.test(base)) continue;
    const candidate = { word, syllables: parts.length, missing: [...missing] };
    pool.push(candidate);
    if (missing.size) (buckets[missing.size] ??= []).push({ ...candidate });

    if (!pronunciations.has(base)) {
      builtIn.eligibleHeadwords++;
      const result = defaultPronunciation(base, phone);
      if (!result) unaided.rejected++;
      else if (result.guessed) unaided.guessed++;
      else builtIn.withoutGuess++;
      pronunciations.set(base, result);
    }
    const result = pronunciations.get(base);
    if (result && result.phones === phones.join(" ")) {
      if (result.guessed) unaided.guessedMatchingAnyVariant++;
      else builtIn.matchingAnyVariant++;
      pronunciations.set(base, null);
    }
  }
  if (dictionary.size === skippedNoVowel)
    throw Error("Provide pronunciations with vowels.");
  unaided.eligibleHeadwords = builtIn.eligibleHeadwords;
  unaided.matchingAnyVariant =
    builtIn.matchingAnyVariant + unaided.guessedMatchingAnyVariant;
  if (unaided.eligibleHeadwords)
    unaided.matchRate = unaided.matchingAnyVariant / unaided.eligibleHeadwords;
  const stats = {};
  const entries = [...contexts.values()];
  for (const name of orders)
    stats[name] = tally(entries.filter((entry) => entry.order === name));
  const source = {
    sha256: createHash("sha256").update(text).digest("hex"),
    pronunciations: dictionary.size - skippedNoVowel,
    skippedNoVowel,
    selectable: pool.length,
  };
  const keys = [];
  const greedy = plan(buckets, stats, keys);
  const byKey = new Map(pool.map((item) => [item.word, item]));
  const prefixes = new Set(greedy.checkpoints.map((p) => p.words));
  for (const order of Object.values(greedy.milestones))
    for (const metric of Object.values(order))
      for (const level of [90, 95, 99, 100]) prefixes.add(metric["at" + level]);
  const random = randomBaseline(
    pool,
    stats,
    greedy.checkpoints,
    keys.map((key) => byKey.get(key)),
    prefixes,
  );
  if (planFile !== undefined)
    writeFileSync(planFile, JSON.stringify(keys, null, 2) + "\n", {
      flag: "wx",
    });
  return { source, training, builtIn, ...stats, plan: greedy, unaided, random };
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [path, option, planFile] = process.argv.slice(2);
  if (
    !path ||
    (process.argv.length !== 3 &&
      (process.argv.length !== 5 || option !== "--plan" || !planFile))
  )
    throw Error(
      "Run node training/english-coverage.mjs /path/to/cmudict.dict [--plan file.json]",
    );
  const report = englishCoverage(readFileSync(path, "utf8"), contacts(), {
    planFile,
  });
  console.log(JSON.stringify(report, null, 2));
}
