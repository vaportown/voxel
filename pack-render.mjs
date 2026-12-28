// A pack can be in use by several scenes. Never replace another voice's
// predictors. Drop the compiled weights when their owner is collected.
const renderers = new WeakMap();

async function compile(mode, weights) {
  if (mode === "speech") {
    const { createSpeechRenderer } = await import("./speech-engine.mjs");
    return createSpeechRenderer(weights);
  }
  const { createSingingRenderer } = await import("./singing-engine.mjs");
  return createSingingRenderer(weights);
}

export async function renderPack(mode, weights, line, voice, preset) {
  if (mode === "singing" && preset === "studio") {
    if (weights) throw Error("Studio singing uses the built-in English models.");
    const { renderStudioSinging } = await import("./studio-singing.mjs");
    return renderStudioSinging(line, voice);
  }
  if (!weights) {
    if (mode === "speech") {
      const { renderSpeech } = await import("./cpu-speech.mjs");
      return renderSpeech(line, voice, preset);
    }
    const { renderSinging } = await import("./singing.mjs");
    return renderSinging(line, voice, preset);
  }
  let pending = renderers.get(weights);
  if (!pending) {
    pending = compile(mode, weights).catch((error) => {
      // Reject all waiting takes together. A later take can retry the import.
      renderers.delete(weights);
      throw error;
    });
    renderers.set(weights, pending);
  }
  const render = await pending;
  return render(line, voice, preset);
}
