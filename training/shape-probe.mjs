// Run separately from speech selection. Keep the original 200 Hz control
// audit and measure spectral movement on its unused vowels at other pitches.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { plan, vowel } from "../plan.mjs";
import { presets, rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { analyze } from "../trajectory.mjs";
import { design, evaluate, features, hz } from "./auto-listen.mjs";
import { nuclei, songMetrics } from "./lab-song.mjs";
import { renderer } from "./shape-render.mjs";

const work = process.argv[2];
const winner = process.argv[3] === "winner";
const range = process.argv[3] === "range";
const tract = process.argv[3] === "tract";
const register = tract || range || winner || process.argv[3] === "register";
if (!work || (!register && process.argv[3]) || process.argv.length > 4)
  throw Error("Use node training/shape-probe.mjs WORK [register|winner|range|tract]");
const render = renderer(work);
const seed = 1729, probes = design(seed);
const held = Object.keys(vowel).filter(ipa => probes.every(p => ipa !== p.ipa));
const names = tract ? ["sm2", "st0"] : range ? ["rp2", "rt0"] : winner ? ["k4", "kt0", "kt4"]
  : register ? ["m4", "t0", "t4", "t5"] : ["m4", "t0", "t1", "t2", "t3"];
const same = new Map();
const neutral = presets.lyric.scale;
const step = Math.log1p(10000 / 700) / 39;
const centers = Float64Array.from({ length: 40 }, (_, i) => 700 * Math.expm1(i * step));

function line(ipa, f) {
  const pitch = 69 + 12 * Math.log2(f / 440);
  return [[pitch, 0.5, ipa, { pitch: [pitch, pitch, pitch], gain: 1, onset: 0, coda: 0 }]];
}

function take(name, key, score, voice) {
  const pcm = render(name, score, voice);
  if (!pcm.some(Boolean) || !pcm.every(v => Math.abs(v) <= 1))
    throw Error("Invalid control probe audio");
  if (key) {
    const bytes = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength);
    if (!same.has(key)) same.set(key, bytes);
    if (!bytes.equals(same.get(key))) throw Error("Different neutral waveform for " + key);
  }
  return pcm;
}

function middle(pcm) {
  if (pcm.length !== rate / 2) throw Error("Vowel duration changed");
  return pcm.subarray(0.15 * rate, 0.35 * rate);
}

function read(name, { ipa, seed }, change) {
  const key = Object.keys(change).length ? null : ipa + hz;
  return features(middle(take(name, key, line(ipa, hz), { lead: 0, vibrato: 0, seed, ...change })));
}

function envelope(pcm) {
  const frames = analyze(middle(pcm)).slice(2, -2);
  const mean = new Float64Array(40);
  for (const row of frames)
    for (let j = 0; j < 40; j++) mean[j] += row[j] / frames.length;
  return mean.map((v, j) =>
    (2 * v + mean[Math.max(0, j - 1)] + mean[Math.min(39, j + 1)]) / 4);
}

// Estimate a shift by matching the whole smoothed log envelope after
// removing a constant level difference. Both upward and downward shifts
// compete in the same search, without supplying the requested value.
function shift(before, after) {
  let best = Infinity, percent = 0;
  for (let i = -25; i <= 25; i++) {
    let sum = 0, squared = 0, count = 0;
    for (let j = 0; j < centers.length; j++) {
      const f = centers[j];
      if (f < 500 || f > 4200) continue;
      const bin = Math.log1p(f / (1 + i / 100) / 700) / step;
      const k = Math.floor(bin);
      const diff = before[k] + (bin - k) * (before[k + 1] - before[k]) - after[j];
      sum += diff;
      squared += diff * diff;
      count++;
    }
    const error = squared / count - (sum / count) ** 2;
    if (error < best || (error === best && Math.abs(i) < Math.abs(percent))) {
      best = error;
      percent = i;
    }
  }
  return percent;
}

function measure(pcm, score) {
  const frame = middle(pcm);
  const rmsDb = 10 * Math.log10(frame.reduce((s, v) => s + v * v, 0) / frame.length);
  try {
    const m = songMetrics(score, pcm, nuclei(plan(score, 0)));
    return { rmsDb, pitchCents: m.pitchMedianCents, grossRate: m.grossRate,
      voicedFraction: m.voicedFraction };
  } catch (e) {
    if (e.message !== "Missing sustained pitch") throw e;
    return { rmsDb, pitchCents: null, grossRate: null, voicedFraction: 0 };
  }
}

function transfer(name, pitches) {
  const rows = [];
  for (const [j, ipa] of held.entries()) {
    for (const hz of pitches) {
      const score = line(ipa, hz);
      const voice = { seed: seed + 17 + j, lead: 0, vibrato: 0 };
      const original = take(name, ipa + hz, score, voice);
      const baseline = measure(original, score), before = envelope(original);
      for (const scale of [0.91, 1.15]) {
        const pcm = take(name, null, score, { ...voice, scale });
        const changed = measure(pcm, score);
        const percent = shift(before, envelope(pcm));
        const direction = Math.sign(percent * (scale - neutral));
        rows.push({ ipa, hz, scale, baseline, changed, percent,
          deltaDb: changed.rmsDb - baseline.rmsDb,
          decision: direction === 0 ? "tie" : direction > 0 ? "win" : "miss" });
      }
    }
  }
  const byPitch = Object.fromEntries(pitches.map(hz =>
    [hz, summarize(rows.filter(r => r.hz === hz))]));
  return { ...summarize(rows), byPitch, rows };
}

function summarize(rows) {
  const count = key => rows.filter(r => r.decision === key).length;
  const originals = [...new Map(rows.map(r => [r.ipa + r.hz, r.baseline])).values()];
  const mean = fn => rows.reduce((sum, r) => sum + fn(r), 0) / rows.length;
  return { wins: count("win"), ties: count("tie"), misses: count("miss"),
    meanAbsLevelChangeDb: mean(r => Math.abs(r.deltaDb)),
    maxAbsLevelChangeDb: Math.max(...rows.map(r => Math.abs(r.deltaDb))),
    missingPitch: rows.filter(r => r.changed.pitchCents === null).length,
    aboveSemitone: rows.filter(r => r.changed.pitchCents > 100).length,
    nearOctave: rows.filter(r => Math.abs(r.changed.pitchCents - 1200) <= 100).length,
    neutralAboveSemitone: originals.filter(m => m.pitchCents > 100).length,
    neutralMissingPitch: originals.filter(m => m.pitchCents === null).length,
    newAboveSemitone: rows.filter(r => r.baseline.pitchCents !== null &&
      r.baseline.pitchCents <= 100 && r.changed.pitchCents > 100).length };
}

const sentence = speech("Please put the box on the table.").line;
const results = {};
for (const name of names) {
  take(name, "sentence", sentence, {});
  const audit = evaluate(name, probes, read);
  const result = { audit, transfer: transfer(name, [150, 285]) };
  if (register) result.independent = transfer(name, [180, 315]);
  results[name] = { ...result, neutralMatches: same.size };
  console.log(name, "standard scale", audit.scale, "other vowels", result.transfer.byPitch,
    result.independent?.byPitch ?? "");
}
const report = { seed, hz, probes, neutral, held, results, limits: [
  "The standard 200 Hz control check uses eight vowels and same-seed repeats.",
  "Transfer vowels differ from that check and may appear in acoustic training.",
  "A win means the estimated 500 to 4200 Hz envelope moved in the requested direction. A zero percent estimate ties.",
  "Envelope matching in one percent steps cannot identify individual formants.",
  "Pitch error is the median absolute difference in cents from the programmed pitch across voiced windows. Pitch tracking can fail.",
  "Near octave counts errors within 100 cents of 1200. New errors above a semitone exclude neutral takes with missing pitch or error above 100 cents.",
  "Neutral pitch counts use one take per vowel and pitch. Changed counts include both scale settings.",
  ...(register ? ["Independent pitches reuse the transfer vowels and seeds at 180 and 315 Hz."] : []),
  `RMS uses the middle 200 ms. Neutral matches count byte-identical waveforms against ${names[0]}, including one sentence.`,
  "These tests cannot establish perceived quality, intelligibility, or preference.",
] };
writeFileSync(join(work, tract ? "out/tract.json" : range ? "out/range.json" : winner ? "out/winner.json" : register ? "out/register.json" : "out/scale.json"), JSON.stringify(report, null, 2) + "\n");
