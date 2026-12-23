// Render a Voxel score with the locked research voices, without a decoder.
import { writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { parseScore } from "../score.mjs";
import { wav } from "../wav.mjs";
import { speechCore } from "./lab-song.mjs";
import { correct, measure } from "./phase-song.mjs";
import { panelFilters, subtract } from "./lyric.mjs";
import { entryFilters, smoothEntry } from "./lyric-entry.mjs";

export function renderLyric(line, voice = "lowNotch") {
  const filters = panelFilters("lyric-bass");
  if (voice !== "speechCore" && voice !== "upper" && voice !== "fullEntry" && !Object.hasOwn(filters, voice))
    throw Error("Choose speechCore, upper, lowNotch, halfDepth, fullDepth, or fullEntry.");
  const base = speechCore(line);
  if (voice === "speechCore") return base;
  const { cycles, groups } = measure(line);
  const upper = correct(base, cycles, groups, "upper");
  const filter = voice === "fullEntry" ? filters.fullDepth : filters[voice];
  let result = voice === "upper" ? upper : subtract(upper, cycles, groups, filter);
  if (voice === "fullEntry") result = smoothEntry(line, result, cycles, entryFilters.fullEntry);
  if (!result.every(value => Math.abs(value) <= 1)) throw Error("Invalid singing sample.");
  return result;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [target, score, voice, ...extra] = process.argv.slice(2);
  if (!target?.endsWith(".wav") || !score || extra.length)
    throw Error("Supply a new .wav file, a quoted score, and an optional voice.");
  writeFileSync(target, wav(renderLyric(parseScore(score), voice)), { flag: "wx" });
}
