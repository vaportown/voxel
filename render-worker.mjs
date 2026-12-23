import { resample } from "./native-rate.mjs";

async function render({ line, voice, preset }) {
  if (preset === "physical") {
    const { render } = await import("./singer.mjs");
    return render(line, voice);
  }
  if (line.some((row) => row.length === 4)) {
    const { renderSpeech } = await import("./cpu-speech.mjs");
    return renderSpeech(line, voice, preset);
  }
  const { renderSinging } = await import("./singing.mjs");
  return renderSinging(line, voice, preset);
}

self.onmessage = async ({ data }) => {
  try {
    const pcm = resample(await render(data), data.sampleRate);
    self.postMessage({ pcm }, [pcm.buffer]);
  } catch (error) {
    self.postMessage({ error: String(error.message ?? error) });
  }
};
