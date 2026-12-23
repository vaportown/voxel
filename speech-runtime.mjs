export { speech } from "./speech.mjs";
export { parseDictionary } from "./english.mjs";

// Keep the CPU weights out of pages that only need the English planner.
export async function renderSpeech(line, voice, preset) {
  const cpu = await import("./cpu-speech.mjs");
  return cpu.renderSpeech(line, voice, preset);
}
