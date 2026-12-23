// Turn a prefix of the coverage plan into phonetic drills for the teacher.
// Request a different prefix by count without recomputing the greedy order.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { parseDictionary, pronounce } from "../english.mjs";
import { prepare } from "./phones.mjs";

export function drills(keys, dictionary, count) {
  if (
    !Array.isArray(keys) ||
    !Number.isInteger(count) ||
    count < 1 ||
    count > keys.length
  )
    throw Error("Choose a positive count within the pronunciation plan.");
  const seen = new Set(),
    rows = [];
  let words = [],
    ipa = [],
    lexicon = [],
    syllables = 0;
  function flush() {
    if (!words.length) return;
    const text = ipa.join(" ") + ".";
    const row = { text, split: "train", words, syllables };
    if (lexicon.length) row.lexicon = lexicon;
    const { tokens, input } = prepare(row);
    if (tokens.length !== syllables || input.length >= 510)
      throw Error("Unexpected teacher input length.");
    rows.push(row);
    lexicon = [];
    words = [];
    ipa = [];
    syllables = 0;
  }
  for (const word of keys.slice(0, count)) {
    if (!dictionary.has(word) || seen.has(word))
      throw Error("Missing or repeated pronunciation.");
    seen.add(word);
    const parts = pronounce(word, dictionary);
    if (syllables + parts.length > 10) flush();
    const score = parts
      .map(
        ({ stress, ipa }) =>
          (stress === 1 ? "ˈ" : stress === 2 ? "ˌ" : "") + ipa,
      )
      .join(".");
    // Unmarked /IPA/ means primary stress. Preserve dictionary entries
    // without any stress by carrying their pronunciation with the row.
    if (/[ˈˌ]/u.test(score)) ipa.push("/" + score + "/");
    else {
      lexicon.push([word, dictionary.get(word)]);
      ipa.push(word);
    }
    words.push(word);
    syllables += parts.length;
  }
  flush();
  return rows;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [dictionary, plan, count] = process.argv.slice(2);
  const keys = JSON.parse(readFileSync(plan, "utf8"));
  const words = parseDictionary(readFileSync(dictionary, "utf8"));
  console.log(JSON.stringify(drills(keys, words, Number(count)), null, 2));
}
