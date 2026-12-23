import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { parseDictionary } from "./english.mjs";
import { speech } from "./speech.mjs";
import { plan } from "./plan.mjs";
import { retime } from "./retime.mjs";
import { presets, rate, Singer } from "./singer.mjs";
import { renderVoice } from "./voice.mjs";
import { wav } from "./wav.mjs";

try {
  const { values, positionals } = parseArgs({
    options: {
      plan: { type: "boolean" },
      "no-contour": { type: "boolean" },
      ...Object.fromEntries(
        [
          "dictionary",
          "speed",
          "seconds",
          "weights",
          "delivery",
          "clarity",
          "model",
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
    model = "classic",
    voice = "lyric",
    set = "{}",
    out = "speech.wav",
  } = values;
  if (!positionals.length)
    throw Error('Usage: node speak.mjs "Hello, world!" --out hello.wav');
  if (!["classic", "contacts", "source"].includes(model))
    throw Error("Choose classic, contacts, or source for --model.");
  if (model !== "classic" && (values["no-contour"] || clarity !== "off"))
    throw Error("For Contacts or Source, omit --no-contour and --clarity.");
  if (!["off", "formants", "attacks", "combined"].includes(clarity))
    throw Error("Clarity must be off, formants, attacks, or combined.");
  if (values["no-contour"] && clarity !== "off")
    throw Error("Clarity needs the speech filter. Remove --no-contour.");
  if (!Object.hasOwn(presets, voice))
    throw Error("Choose lyric, hush, bright, or low");
  const options = JSON.parse(set);
  if (!options || typeof options !== "object" || Array.isArray(options))
    throw Error("Use a JSON object after --set");
  const { line: original, guesses } = speech(positionals.join(" "), {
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
  const settings = { ...presets[voice], ...options };
  let line = original;
  if (values.seconds !== undefined || values.weights !== undefined) {
    const target =
      values.seconds === undefined
        ? plan(original, settings.lead).seconds
        : Number(values.seconds);
    line = retime(original, target, {
      lead: settings.lead,
      weights: values.weights === undefined ? {} : JSON.parse(values.weights),
    });
  }
  if (values.plan) {
    if (values.out !== undefined) throw Error("Omit --out when using --plan.");
    // Build the physical source to validate the voice and read its exact grid.
    // No samples or neural predictions are needed to plan a performance.
    const source = new Singer(line, settings);
    const syllables = line
      .filter(([pitch]) => pitch !== null)
      .map((row, i) => {
        const { start, end } = source.score.notes[i];
        return {
          index: i,
          ipa: row[2],
          start: Math.round(start * rate),
          end: Math.round(end * rate),
        };
      });
    console.log(
      JSON.stringify({ rate, frames: source.frames, syllables, guesses }),
    );
  } else {
    const pcm = renderVoice(
      line,
      settings,
      model !== "classic"
        ? model
        : clarity === "off"
          ? !values["no-contour"]
          : clarity,
    );
    writeFileSync(out, wav(pcm), { flag: "wx" });
    console.log(out, (pcm.length / rate).toFixed(3) + " s");
  }
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
