// Absolute seconds on the speech renderer's clock. Keep adjacent gestures
// separate so a release can be protected independently of its closure.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { rate } from "../tract.mjs";

export function obstruents(line) {
  const { phones, seconds } = plan(line);
  const spans = [];
  for (const [i, p] of phones.entries()) {
    if (!p.group.speech) continue;
    // The glottal stop has no burst. /h/ uses the vowel tract without
    // the noise filter that marks the other fricatives.
    const kind = p.burst ? "burst" : p.noise || p.symbol === "h" ? "fricative"
      : "pbtdkɡʔ".includes(p.symbol) ? "closure" : null;
    if (!kind) continue;
    // Summing cluster lengths can put an end a few ulps past the next onset.
    const end = Math.min(p.end, phones[i + 1]?.start ?? seconds);
    if (end > p.start) spans.push([p.start, end, kind]);
  }
  return spans;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [text, output, file, ...extra] = process.argv.slice(2);
  if (!text || !output || extra.length)
    throw Error("Supply speech text, a new JSON path, and an optional CMUdict path.");
  let dictionary = null;
  if (file) {
    const data = readFileSync(file);
    if (createHash("sha256").update(data).digest("hex") !==
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22")
      throw Error("Expected the pinned CMUdict dictionary.");
    dictionary = parseDictionary(data.toString("utf8"));
  }
  const { line, guesses } = speech(text, { dictionary });
  if (guesses.length) throw Error("Unverified pronunciations for " + guesses.join(", "));
  const samples = Math.round(plan(line).seconds * rate);
  if (samples > 30 * rate) throw Error("Expected at most 30 seconds of speech.");
  const timing = { rate, samples, events: obstruents(line) };
  writeFileSync(output, JSON.stringify(timing) + "\n", { flag: "wx" });
}
