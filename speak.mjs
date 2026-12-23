import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { parseDictionary } from "./english.mjs";
import { speech } from "./speech.mjs";
import { presets, rate } from "./singer.mjs";
import { renderVoice } from "./voice.mjs";
import { wav } from "./wav.mjs";

try {
  const { values, positionals } = parseArgs({
    options: {
      "no-contour": { type: "boolean" },
      ...Object.fromEntries(
        [
          "dictionary",
          "speed",
          "delivery",
          "clarity",
          "pitch",
          "expression",
          "intonation",
          "accent",
          "rhythm",
          "voice",
          "set",
          "out",
        ].map((key) => [key, { type: "string" }]),
      ),
    },
    allowPositionals: true,
  });
  const {
    dictionary,
    speed = 1,
    pitch = 175,
    expression = 1,
    intonation,
    rhythm = 1,
    clarity = "off",
    voice = "lyric",
    set = "{}",
    out = "speech.wav",
  } = values;
  if (!positionals.length)
    throw Error('Usage: node speak.mjs "Hello, world!" --out hello.wav');
  if (!["off", "formants", "attacks", "combined"].includes(clarity))
    throw Error("Clarity must be off, formants, attacks, or combined.");
  if (values["no-contour"] && clarity !== "off")
    throw Error("Clarity needs the speech filter. Remove --no-contour.");
  if (!Object.hasOwn(presets, voice))
    throw Error("Choose lyric, hush, bright, or low");
  const options = JSON.parse(set);
  if (!options || typeof options !== "object" || Array.isArray(options))
    throw Error("Use a JSON object after --set");
  const { line, guesses } = speech(positionals.join(" "), {
    speed: Number(speed),
    delivery: values.delivery,
    pitch: Number(pitch),
    expression: Number(expression),
    intonation,
    rhythm: Number(rhythm),
    accent: values.accent,
    dictionary: dictionary
      ? parseDictionary(readFileSync(dictionary, "utf8"))
      : null,
  });
  if (guesses.length)
    console.error("Guessed pronunciations for " + guesses.join(", "));
  const pcm = renderVoice(
    line,
    { ...presets[voice], ...options },
    clarity === "off" ? !values["no-contour"] : clarity,
  );
  writeFileSync(out, wav(pcm), { flag: "wx" });
  console.log(out, (pcm.length / rate).toFixed(3) + " s");
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
