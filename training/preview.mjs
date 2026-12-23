// Audition a quantized output-layer fit without replacing a shipped model.
import { readFileSync, writeFileSync } from "node:fs";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { renderWithProfile } from "../voice.mjs";
import { wav } from "../wav.mjs";

const [model, text, output, file, ...extra] = process.argv.slice(2);
if (!model || !text || !output || extra.length)
  throw Error("Provide adapted.json, speech text, a new WAV path, and an optional CMUdict path.");
const profile = JSON.parse(readFileSync(model, "utf8"));
if (profile?.version !== 4) throw Error("Expected a version 4 speech profile.");
const dictionary = file ? parseDictionary(readFileSync(file, "utf8")) : null;
const { line, guesses } = speech(text, { dictionary });
if (guesses.length) console.warn("Guessed pronunciations for " + guesses.join(", "));
const pcm = renderWithProfile(line, {}, profile, "projection");
writeFileSync(output, wav(pcm), { flag: "wx" });
