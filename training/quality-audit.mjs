// Use a sustained vowel so the same window can be compared across settings.
// Timing and phase are fixed. These measurements do not rank naturalness.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { createVoice, sourceVoice, selected } from "../voice.mjs";
import { features, hz } from "./auto-listen.mjs";

const pitch = 69 + 12 * Math.log2(hz / 440);
const settings = {
  neutral: {},
  breath: { breath: 0.92 },
  effort: { effort: 0.96 },
  scale: { scale: 0.88 },
  roughness: { roughness: 0.9 },
};

function measure(pcm) {
  const stats = features(pcm);
  for (const k of Object.keys(stats)) stats[k] = Number(stats[k].toFixed(5));
  return stats;
}

export function audit(mode, method = selected) {
  const song = mode === "sung";
  const note = [pitch, 0.6, "ɑ"];
  if (!song)
    note.push({ pitch: [pitch, pitch, pitch], gain: 1, onset: 0, coda: 0 });
  const result = {};
  for (const [key, change] of Object.entries(settings)) {
    const voice = { lead: 0, vibrato: 0, ...change };
    const stream =
      mode === "source"
        ? sourceVoice([note], voice, method)
        : createVoice([note], voice, mode === "classic" ? true : mode);
    const out = new Float32Array(stream.frames);
    stream.read(out);
    if (
      out.length !== 14400 ||
      !out.every((x) => Number.isFinite(x) && Math.abs(x) <= 1)
    )
      throw Error("Invalid voice probe");
    result[key] = measure(out.subarray(3600, 12000));
  }
  return result;
}
if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const method = process.argv[2]
    ? JSON.parse(readFileSync(process.argv[2], "utf8")).winner
    : selected;
  const report = { method, hz, settings };
  for (const mode of ["classic", "contacts", "source", "sung"])
    report[mode] = audit(mode, method);
  console.log(JSON.stringify(report, null, 2));
}
