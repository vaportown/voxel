// Save only intermediate audio in the runner's temporary directory. Measure
// actual oscillator cycles at the same locations as both pitch estimators.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Singer, rate } from "../singer.mjs";
import { nuclei, singVariants, songCases, songMetrics } from "./lab-song.mjs";

const dir = process.argv[2];
mkdirSync(dir, { recursive: true });
const comb = process.argv[3] === "comb" && (await import("./lab-harmonics.mjs")).protect;
const observations = [];
for (const [i, { line, text, pitch, ms }] of songCases().entries()) {
  const singer = new Singer(line);
  const cycles = new Float64Array(singer.frames + 1);
  let last = 0;
  singer.excite = function (output) {
    const delta = this.phase - last;
    cycles[this.position + 1] = cycles[this.position] + (delta < 0 ? 1 + delta : delta);
    last = this.phase;
    return output;
  };
  const carrier = new Float32Array(singer.frames);
  singer.read(carrier);
  const variants = singVariants(line);
  if (comb) {
    for (const [name, base] of [["combSong", "song"], ["combSpeech", "speechCore"]]) {
      const pcm = comb(line, variants[base].pcm);
      if (pcm.length !== singer.frames || !pcm.every((v) => Math.abs(v) <= 1))
        throw Error("Invalid comb take");
      variants[name] = { pcm, metrics: songMetrics(line, pcm) };
    }
  }
  const songNames = Object.keys(variants);
  for (const [name, { pcm }] of Object.entries({ carrier: { pcm: carrier }, ...variants }))
    writeFileSync(join(dir, `${i}-${name}.f32`), pcm);
  const windows = [];
  for (const group of nuclei(singer.score).values()) {
    for (const note of group.notes) {
      const target = 440 * 2 ** ((note.pitch - 69) / 12);
      for (const start of note.windows) {
        const hz = (cycles[start + 960] - cycles[start]) * rate / 960;
        windows.push({ target, hz, time: (start + 480) / rate });
      }
    }
  }
  observations.push({ i, text, pitch, ms, windows, names: ["carrier", ...songNames],
    metrics: Object.fromEntries(songNames.map((n) => [n, variants[n].metrics])) });
}
writeFileSync(join(dir, "windows.json"), JSON.stringify(observations));
