// Reuse the range panel for diagnosis. Only the sonorant and early
// attack can change. Score the entry separately from the vowel core.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { plan } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { songMetrics, speechCore } from "./lab-song.mjs";
import { grid, panelFilters, subtract } from "./lyric.mjs";
import { entryFilters, entryTimes, smoothEntry } from "./lyric-entry.mjs";
import { correct, measure } from "./phase-song.mjs";

export function entryTakes(line) {
  const { cycles, groups, windows } = measure(line);
  const upper = correct(speechCore(line), cycles, groups, "upper");
  const base = subtract(upper, cycles, groups, panelFilters("lyric-range").fullDepth);
  const notes = plan(line).notes;
  const attacks = entryTimes(line).map(time => {
    const center = Math.round(time * rate);
    const note = notes.find(n => n.start <= time && time < n.end);
    if (!note || center < 480 || center + 480 >= cycles.length)
      throw Error("Missing note or truncated attack");
    const oscillator = (cycles[center + 480] - cycles[center - 480]) * rate / 960;
    return { time: center / rate, oscillator, target: 440 * 2 ** ((note.pitch - 69) / 12) };
  });
  const audio = { fullDepth: base };
  for (const [name, config] of Object.entries(entryFilters))
    audio[name] = smoothEntry(line, base, cycles, config);
  return { audio, attacks, groups, windows };
}

function render(work, split, part) {
  const rows = JSON.parse(readFileSync(join(work, split + ".json")));
  const cases = grid("lyric-range"), output = {};
  for (let i = Number(part); i < rows.length; i += 4) {
    const { line, text, pitch, ms } = cases[i];
    const row = rows[i];
    if (text !== row.text || pitch !== row.pitch || ms !== row.ms)
      throw Error("Unexpected entry score");
    const { audio, attacks, groups, windows } = entryTakes(line);
    const metrics = {}, samples = audio.fullDepth.length;
    if (JSON.stringify(row.names) !== JSON.stringify(Object.keys(audio))) throw Error("Unexpected entry voices");
    for (const [name, pcm] of Object.entries(audio)) {
      if (pcm.length !== samples || !pcm.every(v => Math.abs(v) <= 1))
        throw Error("Invalid entry render");
      metrics[name] = songMetrics(line, pcm, groups);
      writeFileSync(join(work, split + "-" + i + "-" + name + ".f32"), pcm);
    }
    output[i] = { samples, metrics, windows, attacks };
  }
  writeFileSync(join(work, split + "-" + part + "-audio.json"), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") {
    const rows = grid("lyric-range").map(({ text, pitch, ms }, index) => ({ text, pitch, ms, index }));
    console.log(JSON.stringify({ filters: entryFilters, rows }));
  } else render(...process.argv.slice(2));
}
