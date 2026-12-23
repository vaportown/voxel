// Probe the locked choice after selection. Neither control scores nor render
// times participate in the tournament.
import { readFileSync, writeFileSync } from "node:fs";
import { isAbsolute, join } from "node:path";
import { rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { design, evaluate, features, hz } from "./auto-listen.mjs";
import { physicalNames, speakCase } from "./intervene.mjs";

const [work, mode, ...extra] = process.argv.slice(2);
if (!work || !isAbsolute(work) || (mode && !["lab", "phase", "shape"].includes(mode)) || extra.length)
  throw Error("Provide an absolute search work directory.");
const load = (path) => JSON.parse(readFileSync(join(work, path + ".json"), "utf8"));
const { winner } = load("out/locked");
const fitted = typeof winner === "string" && /^w(?:0\d|1[0-5])$/.test(winner);
if (!mode && !fitted && !physicalNames.includes(winner))
  throw Error("Expected a locked weight or physical candidate.");
const base = load("cache/adapted");
const lab = mode === "shape" ? (await import("./shape-render.mjs")).renderer(work)
  : mode === "phase" ? (await import("./phase-render.mjs")).renderer(work)
  : mode && (await import("./lab-render.mjs")).renderer(work);
const profile = !mode && fitted ? load("out/" + winner) : base;
const names = ["base", winner];

function render(name, line, voice) {
  if (lab) return lab(name, line, voice);
  return speakCase(line, name === "base" ? base : profile,
    fitted ? "base" : name, undefined, voice);
}

const seed = 1729;
const probes = design(seed);
const pitch = 69 + 12 * Math.log2(hz / 440);
function measure(name, { ipa, seed }, change) {
  const gesture = { pitch: [pitch, pitch, pitch], gain: 1, onset: 0, coda: 0 };
  const pcm = render(name, [[pitch, 0.5, ipa, gesture]], {
    lead: 0, vibrato: 0, seed, ...change,
  });
  if (pcm.length !== rate / 2 || !pcm.every((v) => Math.abs(v) <= 1))
    throw Error("Invalid vowel render.");
  return features(pcm.subarray(0.15 * rate, 0.35 * rate));
}
const controls = Object.fromEntries(names.map((name) => [name, evaluate(name, probes, measure)]));

// Isolated vowels cannot exercise the stop interventions. Time one fixed
// sentence after a warm-up per model, alternating which renderer runs first.
const text = "Please put the box on the table.";
const { line, guesses } = speech(text);
if (guesses.length) throw Error("Expected dictionary pronunciations.");
const times = { base: [], [winner]: [] };
let samples;
for (let i = 0; i <= 4; i++) {
  for (const name of i % 2 ? names : [...names].reverse()) {
    const start = performance.now();
    const pcm = render(name, line);
    const ms = performance.now() - start;
    samples ??= pcm.length;
    if (pcm.length !== samples || !pcm.some(Boolean) || !pcm.every((v) => Math.abs(v) <= 1))
      throw Error("Invalid or unmatched speech render.");
    if (i) times[name].push(ms);
  }
}
const warm = { text, audioSeconds: samples / rate };
for (const name of names) {
  const ms = times[name];
  const meanMs = ms.reduce((a, b) => a + b) / ms.length;
  warm[name] = { ms, meanMs, timesRealtime: warm.audioSeconds * 1000 / meanMs };
}
const report = { seed, hz, winner, probes, controls, warm };
writeFileSync(join(work, "out/controls.json"), JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify({ winner, controls, warm }));
