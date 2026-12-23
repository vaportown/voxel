// Use a sustained vowel so the same window can be compared across settings.
// Timing and phase are fixed. These measurements do not rank naturalness.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { rate } from "../singer.mjs";
import { createVoice, sourceVoice, selected } from "../voice.mjs";
import { analyze } from "../trajectory.mjs";

const hz = 200;
const pitch = 69 + 12 * Math.log2(hz / 440);
const settings = {
  neutral: {},
  breath: { breath: 0.92 },
  effort: { effort: 0.96 },
  scale: { scale: 0.88 },
  roughness: { roughness: 0.9 },
};

function correlation(pcm, lag) {
  let xy = 0,
    xx = 0,
    yy = 0;
  for (let i = lag; i < pcm.length; i++) {
    const x = pcm[i - lag],
      y = pcm[i];
    xy += x * y;
    xx += x * x;
    yy += y * y;
  }
  return xy / Math.sqrt(xx * yy);
}

function measure(pcm) {
  const t = rate / hz;
  const one = correlation(pcm, t),
    two = correlation(pcm, 2 * t);
  const frames = analyze(pcm).slice(2, -2);
  let low = 0,
    high = 0,
    center = 0,
    energy = 0;
  for (const frame of frames) {
    for (let i = 0; i < frame.length; i++) {
      const f = 700 * Math.expm1((i * Math.log1p(10000 / 700)) / 39);
      const power = 10 ** (frame[i] / 10) * (700 + f);
      if (f < 1000) low += power;
      if (f > 2000) high += power;
      if (f >= 350 && f <= 3500) {
        center += power * f;
        energy += power;
      }
    }
  }
  const stats = {
    correlation2T: two,
    alternateCycles: two - one,
    trebleToBassDb: 10 * Math.log10(high / low),
    centroidHz: center / energy,
  };
  for (const k of Object.keys(stats)) {
    if (!Number.isFinite(stats[k])) throw Error("Missing vowel energy");
    stats[k] = Number(stats[k].toFixed(5));
  }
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
