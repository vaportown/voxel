import { resample } from "./native-rate.mjs";
import { renderPack } from "./pack-render.mjs";

// One worker runs one take at a time. The scene sends an acoustic model
// only when this worker changes voices or switches modes.
let current;
async function render({ line, voice, preset, weights }) {
  const mode = line.some((row) => row.length === 4) ? "speech" : "singing";
  if (weights === "reuse") {
    if (current?.mode !== mode) throw Error("Missing voice pack in worker.");
  } else {
    current = weights ? { mode, weights } : null;
  }
  if (preset === "physical") {
    const { render } = await import("./singer.mjs");
    return render(line, voice);
  }
  return renderPack(mode, current?.weights, line, voice, preset);
}

self.onmessage = async ({ data }) => {
  try {
    const pcm = resample(await render(data), data.sampleRate);
    self.postMessage({ pcm }, [pcm.buffer]);
  } catch (error) {
    current = null;
    self.postMessage({ error: String(error.message ?? error) });
  }
};
