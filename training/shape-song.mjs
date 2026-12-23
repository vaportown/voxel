// Synthesize the interior of each upper-register vowel on one phase clock.
// Keep the previous three-tap filter at transitions and in the low register.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { analyze } from "../trajectory.mjs";
import { singVariants, songMetrics } from "./lab-song.mjs";
import { correct, measure } from "./phase-song.mjs";

const lyrics = [
  "Every word you say is music.",
  "Open your window to music.",
  "Will that train come home?",
  "I hear two songs tonight.",
  "My little world feels lighter.",
  "The evening sky looks different.",
  "Where have our voices been?",
  "Your love keeps me singing.",
  "A blue moon at noon.",
  "Tomorrow can bring a song.",
  "We left before our first song.",
  "Bring that bright guitar downtown.",
];

export function grid() {
  const cases = [];
  for (const pitch of [53, 65]) {
    for (const ms of [270, 560]) {
      for (const text of lyrics) {
        const score = speech(text);
        if (score.guesses.length) throw Error("Missing lyric pronunciation " + score.guesses);
        const line = score.line.map(([, , ipa], j) =>
          [pitch + [0, 4, 2, 7, 5, 2, 4, 0][j % 8], ms / 1000, ipa]);
        line.push([line.at(-1)[0] - 2, 0.7 * (ms / 1000), "-"]);
        cases.push({ text, pitch, ms, line });
      }
    }
  }
  return cases;
}

function ease(x) {
  const u = Math.min(1, Math.max(0, x));
  return u * u * (3 - 2 * u);
}

const hop = 240;
const tau = 2 * Math.PI;
const spacing = Math.log1p(10000 / 700) / 39;
const centers = Float64Array.from({ length: 40 }, (_, i) => 700 * Math.expm1(spacing * i));
// Reconstruct mean bin power as in trajectory.mjs. Integrating a unit
// sinusoid through the 30 ms Hann window gives an area of 50 Hz.
const bandwidth = new Float64Array(40);
for (let k = 0; k * rate / 1024 <= 10000; k++) {
  const x = Math.log1p(k * rate / 1024 / 700) / spacing;
  const i = Math.floor(x);
  bandwidth[i] += (1 - (x - i)) * rate / 1024;
  bandwidth[i + 1] += (x - i) * rate / 1024;
}

// Split energy continuously between the two nearest harmonic numbers.
// Reserve a small part for the fundamental even above a low first formant.
function amplitudes(row, hz) {
  const gain = new Float64Array(40);
  const amount = ease((hz - 270) / 40);
  if (!amount) return { gain, amount };
  let total = 0;
  for (let j = 0; j < 40; j++) {
    const p = bandwidth[j] * 10 ** (row[j] / 10) / 50;
    const u = Math.max(1, centers[j] / hz);
    const k = Math.floor(u);
    gain[k] += (1 - (u - k)) * p;
    gain[k + 1] += (u - k) * p;
    total += p;
  }
  gain[1] += Math.max(0, 0.10 * total - gain[1]);
  for (let k = 1; k < gain.length; k++) gain[k] = Math.sqrt(gain[k]);
  return { gain, amount };
}

export function resynthesize(upper, cycles, groups, mix) {
  if (cycles.length !== upper.length + 1 || !(mix >= 0 && mix <= 1))
    throw Error("Expected a matching oscillator and a mix from zero to one");
  const levels = analyze(upper).map((row, j) => {
    const lo = Math.max(0, j * hop - hop / 2), hi = Math.min(upper.length, j * hop + hop / 2);
    return amplitudes(row, (cycles[hi] - cycles[lo]) * rate / (hi - lo));
  });
  const out = upper.slice();
  for (const { start, end, notes } of groups.values()) {
    if (!notes.length) continue;
    const first = Math.ceil((start + .03) * rate), last = Math.floor((end - .03) * rate);
    let peak = 0;
    for (let i = first; i < last; i++) {
      const j = Math.floor(i / hop), u = i / hop - j;
      const a = levels[j], b = levels[j+1];
      const depth = mix * ((1-u) * a.amount + u * b.amount);
      if (depth) {
        const phase = tau * cycles[i + 1];
        let tone = 0;
        for (let k = 1; k < a.gain.length; k++) {
          const amplitude = (1-u) * a.gain[k] + u * b.gain[k];
          if (amplitude) tone += amplitude * Math.sin(k * phase - .055 * k * (k-1));
        }
        out[i] += depth * (tone - upper[i]);
      }
      peak = Math.max(peak, Math.abs(out[i]));
    }
    // Use one gain per nucleus, including held notes. The 30 ms fades
    // finish before the first measured window and start after the last.
    let before = 0, after = 0;
    for (const { windows } of notes) {
      for (const at of windows) {
        for (let i = at; i < at + 960; i++) {
          before += upper[i] ** 2;
          after += out[i] ** 2;
        }
      }
    }
    if (!(before > 0 && after > 0)) throw Error("Expected a voiced nucleus");
    const gain = Math.min(1 / peak, Math.sqrt(before / after));
    for (let i = first; i < last; i++) {
      const distance = Math.min(i / rate - start, end - i / rate);
      out[i] = upper[i] + ease((distance - .03) / .03) * (gain * out[i] - upper[i]);
    }
  }
  return out;
}

const mixes = { hybrid: .55, harmonic: 1 };
function render(work, split, part) {
  const rows = JSON.parse(readFileSync(join(work, split + ".json")));
  const cases = grid();
  const output = {};
  for (let i = Number(part); i < rows.length; i += 4) {
    const { line, text, pitch, ms } = cases[i];
    if (text !== rows[i].text || pitch !== rows[i].pitch || ms !== rows[i].ms)
      throw Error("Unexpected melody");
    const { groups, cycles, windows } = measure(line);
    const base = singVariants(line).speechCore;
    const upper = correct(base.pcm, cycles, groups, "upper");
    const samples = upper.length;
    const metrics = {};
    for (const name of rows[i].names) {
      const pcm = name === "speechCore" ? base.pcm : name === "upper" ? upper :
        resynthesize(upper, cycles, groups, mixes[name]);
      if (pcm.length !== samples || !pcm.every(v => Math.abs(v) <= 1))
        throw Error("Invalid harmonic output");
      metrics[name] = name === "speechCore" ? base.metrics : songMetrics(line, pcm, groups);
      writeFileSync(join(work, `${split}-${i}-${name}.f32`), pcm);
    }
    output[i] = { samples, metrics, windows };
  }
  writeFileSync(join(work, `${split}-${part}-audio.json`), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") {
    console.log(JSON.stringify(grid().map(({ text, pitch, ms }, index) => ({ text, pitch, ms, index }))));
  } else render(...process.argv.slice(2));
}
