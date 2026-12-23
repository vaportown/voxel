import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { Singer, rate } from "../singer.mjs";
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

function ease(x) {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2 * u);
}

// The narrow setting applies the correction below 2 kHz, tapering through
// the transition band of a centered 49-tap Hann-windowed sinc.
const kernel = Float64Array.from({ length: 49 }, (_, i) => {
  const t = i - 24;
  const sinc = t ? Math.sin(Math.PI * t / 6) / (Math.PI * t) : 1 / 6;
  return sinc * (0.5 + 0.5 * Math.cos(Math.PI * t / 24));
});
const norm = kernel.reduce((a, b) => a + b);

function interpolate(x, at) {
  const i = Math.floor(at);
  return x[i] + (at - i) * (x[i + 1] - x[i]);
}

// Find samples one measured oscillator cycle before and after each sample.
// The pointers only move forward, including during glides and vibrato.
export function correct(pcm, cycles, groups, name) {
  if (!["upper", "narrow", "thirds"].includes(name)) throw Error("Unknown correction");
  const out = pcm.slice(), change = new Float32Array(pcm.length);
  let left = 1, right = 1, early = 1, late = 1;
  for (const { start, end, notes } of groups.values()) {
    if (!notes.length) continue;
    const first = Math.ceil((start + 0.03) * rate), last = Math.floor((end - 0.03) * rate);
    for (let i = first; i < last; i++) {
      const phase = cycles[i + 1];
      while (cycles[left + 1] < phase - 1) left++;
      while (cycles[right + 1] < phase + 1) right++;
      const a = left - 1 + (phase - 1 - cycles[left]) / (cycles[left + 1] - cycles[left]);
      const b = right - 1 + (phase + 1 - cycles[right]) / (cycles[right + 1] - cycles[right]);
      const inner = interpolate(pcm, a) + interpolate(pcm, b) - 2 * pcm[i];
      if (name === "thirds") {
        // Convolving [1,2,1]/4 with [1,1,1]/3 gives [1,3,4,3,1]/12.
        // It preserves integer harmonics and rejects half and third offsets.
        while (cycles[early + 1] < phase - 2) early++;
        while (cycles[late + 1] < phase + 2) late++;
        const c = early - 1 + (phase - 2 - cycles[early]) / (cycles[early + 1] - cycles[early]);
        const d = late - 1 + (phase + 2 - cycles[late]) / (cycles[late + 1] - cycles[late]);
        const outer = interpolate(pcm, c) + interpolate(pcm, d) - 2 * pcm[i];
        change[i] = ease((2 * rate / (b - a) - 225) / 35) * (3 * inner + outer) / 12;
      } else {
        const gate = ease((2 * rate / (b - a) - 250) / 70);
        change[i] = 0.25 * gate * inner;
      }
    }
    let peak = 0, before = 0, after = 0;
    for (let i = first; i < last; i++) {
      let delta = change[i];
      if (name === "narrow") {
        delta = 0;
        for (let j = 0; j < kernel.length; j++) delta += kernel[j] * change[i + j - 24];
        delta /= norm;
      }
      out[i] += delta;
      peak = Math.max(peak, Math.abs(out[i]));
    }
    for (const { windows } of notes) {
      for (const at of windows) {
        for (let i = at; i < at + 960; i++) {
          before += pcm[i] ** 2;
          after += out[i] ** 2;
        }
      }
    }
    if (!(after > 0 && before > 0)) throw Error("Missing vowel power");
    const gain = Math.min(1 / peak, Math.sqrt(before / after));
    for (let i = first; i < last; i++) {
      const distance = Math.min(i / rate - start, end - i / rate);
      out[i] = pcm[i] + ease((distance - 0.03) / 0.03) * (gain * out[i] - pcm[i]);
    }
  }
  return out;
}

export function measure(line) {
  const singer = new Singer(line);
  const cycles = new Float64Array(singer.frames + 1);
  let previous = 0;
  singer.excite = function (output) {
    const delta = this.phase - previous;
    cycles[this.position + 1] = cycles[this.position] + (delta < 0 ? delta + 1 : delta);
    previous = this.phase;
    return output;
  };
  singer.read(new Float32Array(singer.frames));
  const groups = nuclei(singer.score);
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
