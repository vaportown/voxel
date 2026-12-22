// Optional score preparation. The singer never opens a dictionary.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

import { parseDictionary, pronounce, tokens } from "../english.mjs";
export { parseDictionary, pronounce, tokens, tokenize } from "../english.mjs";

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
