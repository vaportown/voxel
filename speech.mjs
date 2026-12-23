import { tokenize } from "./english.mjs";
import { applyAccent } from "./accents.mjs";
import { deliveryModes, phrase } from "./prosody.mjs";
import { plan } from "./plan.mjs";
import learned from "./delivery-profile.mjs";
import timing from "./timing.mjs";
import conversational from "./rhythm.mjs";

export function speech(
  text,
  {
    speed = 1,
    pitch = 175,
    expression = 1,
    accent = "default",
    intonation = "auto",
    delivery = "classic",
    rhythm = 1,
    dictionary = null,
  } = {},
) {
  if (typeof text !== "string" || !text.trim() || text.length > 10000)
    throw Error("Enter up to 10,000 characters of English text.");
  if (typeof delivery !== "string" || !Object.hasOwn(deliveryModes, delivery))
    throw Error("Delivery must be classic, pitch, timing, half, or full.");
  const profile =
    delivery === "classic" ? null : { ...learned, ...deliveryModes[delivery] };
  if (!["auto", "rise", "fall", "level", "fall-rise"].includes(intonation))
    throw Error("Intonation must be auto, rise, fall, level, or fall-rise.");
  for (const [label, x, low, high] of [
    ["Speed", speed, 0.65, 1.6],
    ["Pitch", pitch, 115, 240],
    ["Expression", expression, 0, 1.5],
    ["Rhythm", rhythm, 0, 1],
  ]) {
    if (!Number.isFinite(x) || x < low || x > high)
      throw Error(label + " must be between " + low + " and " + high + ".");
  }
  const tokens = applyAccent(tokenize(text, dictionary), accent);
  const line = [],
    guesses = new Set();
  let group = [],
    pause = 0;
  function flush(mark) {
    if (!group.length) return;
    if (line.length) line.push([null, pause / Math.sqrt(speed), ""]);
    line.push(
      ...phrase(
        group,
        mark,
        { speed, pitch, expression, intonation, rhythm },
        timing,
        conversational,
        profile,
      ),
    );
    pause = mark === "," ? 0.155 : mark === "!" ? 0.35 : 0.305;
    group = [];
  }
  for (const item of tokens) {
    if (item.pause) {
      flush(item.pause);
      continue;
    }
    if (item.guessed) guesses.add(item.word);
    group.push(item);
  }
  flush(".");
  if (!line.length) throw Error("Enter words to speak.");
  plan(line);
  return { line, guesses: [...guesses] };
}

export { parseDictionary } from "./english.mjs";

// Keep the CPU weights out of pages that only need the English planner.
export async function renderSpeech(line, voice, preset) {
  const cpu = await import("./cpu-speech.mjs");
  return cpu.renderSpeech(line, voice, preset);
}
