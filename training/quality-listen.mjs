// Generate a self-contained listening round from the installed voices.
// Only the HTML comparison has audio. Neither renderer reads recordings.
import { readFileSync, writeFileSync } from "node:fs";
import { parseScore } from "../score.mjs";
import { speech } from "../speech.mjs";
import { renderVoice } from "../voice.mjs";
import { wav } from "../wav.mjs";

const [destination] = process.argv.slice(2);
if (!destination) throw Error("Supply a new output HTML path.");
const template = readFileSync(
  new URL("quality-listen.html", import.meta.url),
  "utf8",
);
if (!template.includes("media-src blob:"))
  throw Error("The listening test must allow local audio blobs.");
const tag = '<script id="trials" type="application/json">[]</script>';
if (template.split(tag).length !== 2)
  throw Error("Missing the listening test data slot.");

function clip(samples) {
  let peak = 0,
    power = 0;
  for (const x of samples) {
    peak = Math.max(peak, Math.abs(x));
    power += x * x;
  }
  if (!Number.isFinite(power) || power <= 0)
    throw Error("Expected audible finite audio.");
  const rms = Math.sqrt(power / samples.length);
  return {
    limit: (rms * 0.94) / peak,
    base64: (target) =>
      Buffer.from(wav(samples.map((x) => x * (target / rms)))).toString(
        "base64",
      ),
  };
}
const changes = { breath: 0.92, effort: 0.96, scale: 0.88, roughness: 0.9 };
const trials = [];
for (const [mode, line, profile] of [
  ["Speech", speech("Can you hear my voice?").line, "source"],
  ["Singing", parseScore("@108 D4 sing E4 me F4:2 home"), "sung"],
]) {
  const baseline = renderVoice(line, { seed: 7 }, profile);
  const neutral = clip(baseline);
  for (const [control, value] of Object.entries(changes)) {
    const pcm = renderVoice(line, { seed: 7, [control]: value }, profile);
    if (
      pcm.length !== baseline.length ||
      !pcm.some((x, i) => x !== baseline[i])
    )
      throw Error("Expected a different voice on the same sample grid.");
    const changed = clip(pcm);
    const target = Math.min(neutral.limit, changed.limit);
    trials.push({
      mode,
      control,
      original: neutral.base64(target),
      changed: changed.base64(target),
    });
  }
}
writeFileSync(
  destination,
  template.replace(tag, () => tag.replace("[]", JSON.stringify(trials))),
  { flag: "wx" },
);
