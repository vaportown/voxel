import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { rate } from "../singer.mjs";
import { carrier, correct } from "../singing-core.mjs";
import { speech } from "../speech.mjs";
import { nuclei, singVariants, songCases, songMetrics } from "./lab-song.mjs";

const lyrics = [
  "The ocean says my name.",
  "We left two lights shining.",
  "Come outside and sing again.",
  "I hear your voice upstairs.",
  "The night train feels like music.",
  "Does anyone hear the wind?",
  "A little moon looks almost new.",
  "Another night feels like home.",
  "Two voices in one dream.",
  "Morning came before our song.",
  "Take my songs over cold water.",
  "Will this music last?",
];

const fresh = [
  "Sing about a sky of blue.",
  "An ocean in your voice.",
  "Leave a light outside for me.",
  "Why did our music stop?",
  "One train goes by my window.",
  "Goodbye to the cold night.",
  "Let our morning shine again.",
  "We came home singing your song.",
  "A new dream for tonight.",
  "Every room feels different today.",
  "I left my guitar downtown.",
  "Will you bring me the sun?",
];

export function grid(split) {
  if (split === "develop") return songCases();
  if (split !== "test" && split !== "thirds") throw Error("Unknown singing grid");
  const rows = [];
  for (const pitch of [53, 65]) {
    for (const ms of [270, 560]) {
      for (const text of split === "thirds" ? fresh : lyrics) {
        const score = speech(text);
        if (score.guesses.length) throw Error("Missing pronunciation for " + score.guesses);
        const d = ms / 1000;
        const line = score.line.map(([, , ipa], j) =>
          [pitch + [0, 4, 2, 7, 5, 2, 4, 0][j % 8], d, ipa]);
        line.push([line.at(-1)[0] - 2, 0.7 * d, "-"]);
        rows.push({ text, pitch, ms, line });
      }
    }
  }
  return rows;
}

export { correct };

export function measure(line) {
  const { cycles, score } = carrier(line);
  const groups = nuclei(score);
  const windows = [];
  for (const group of groups.values()) {
    for (const note of group.notes) {
      for (const start of note.windows) {
        windows.push({ time: (start + 480) / rate, target: 440 * 2 ** ((note.pitch - 69) / 12),
          hz: (cycles[start + 960] - cycles[start]) * rate / 960 });
      }
    }
  }
  return { groups, cycles, windows };
}

function render(work, split, part) {
  const cases = grid(split);
  const rows = JSON.parse(readFileSync(join(work, split + ".json")));
  const output = {};
  for (let i = Number(part); i < rows.length; i += 4) {
    const { line, text, pitch, ms } = cases[i];
    if (text !== rows[i].text || pitch !== rows[i].pitch || ms !== rows[i].ms)
      throw Error("Different singing score");
    const { groups, cycles, windows } = measure(line);
    const variants = singVariants(line);
    const samples = cycles.length - 1;
    const metrics = {};
    for (const name of rows[i].names) {
      const pcm = name === "speechCore" || name === "song" ? variants[name].pcm :
        correct(variants.speechCore.pcm, cycles, groups, name);
      if (pcm.length !== samples || !pcm.every((x) => Math.abs(x) <= 1))
        throw Error("Invalid correction");
      metrics[name] = variants[name]?.metrics ?? songMetrics(line, pcm, groups);
      writeFileSync(join(work, `${split}-${i}-${name}.f32`), pcm);
    }
    output[i] = { samples, metrics, windows };
  }
  writeFileSync(join(work, `${split}-${part}-audio.json`), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") {
    console.log(JSON.stringify(grid(process.argv[3]).map(({ text, pitch, ms }, index) =>
      ({ text, pitch, ms, index }))));
  } else render(...process.argv.slice(2));
}
