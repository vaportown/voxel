import {
  correct,
  createSynthesizer,
  fullDepth,
  lowNotch,
  subtract,
} from "./singing-core.mjs";

// Render the entire score to mono 24 kHz PCM. Both corrections use
// future samples, so this does not expose a live Singer stream.
export function createSingingRenderer(model) {
  const synthesize = createSynthesizer(model);
  return function renderSinging(line, voice = {}, preset = "fullDepth") {
    if (preset !== "lowNotch" && preset !== "fullDepth")
      throw Error("Choose lowNotch or fullDepth for singing");
    if (
      !voice ||
      typeof voice !== "object" ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(voice)) ||
      Reflect.ownKeys(voice).some((key) => typeof key !== "string")
    )
      throw TypeError("Expected a voice settings object");
    const { speechCore, cycles, groups } = synthesize(line, voice);
    const upper = correct(speechCore, cycles, groups, "upper");
    const pcm = subtract(
      upper,
      cycles,
      groups,
      preset === "fullDepth" ? fullDepth : lowNotch,
    );
    if (!pcm.every((value) => Math.abs(value) <= 1))
      throw Error("Invalid singing sample");
    return pcm;
  };
}
