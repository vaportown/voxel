// Keep the filtered vowel and reinforce the first harmonic on the Singer clock.
// Select one phase per nucleus, including held notes, by projection onto sine
// and cosine. Scale the added tone by the local vowel power.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { rate } from "../singer.mjs";
import { correct, measure } from "./phase-song.mjs";
import { grid, resynthesize } from "./shape-song.mjs";
import { singVariants, songMetrics } from "./lab-song.mjs";

function fade(x) {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2*u);
}

export function anchor(pcm, cycles, groups, power) {
  if (cycles.length !== pcm.length+1 || !(power >= 0 && power <= 1))
    throw Error("Expected oscillator cycles and a power fraction");
  const out = pcm.slice();
  const sum = new Float64Array(pcm.length + 1);
  for (let i = 0; i < pcm.length; i++) sum[i+1] = sum[i] + pcm[i] ** 2;
  const angle = i => 2 * Math.PI * cycles[i+1];
  for (const { start, end, notes } of groups.values()) {
    if (!notes.length) continue;
    const first = Math.ceil((start + .03) * rate), last = Math.floor((end - .03) * rate);
    let x = 0, y = 0;
    for (let i = first; i < last; i++) {
      x += pcm[i] * Math.cos(angle(i));
      y += pcm[i] * Math.sin(angle(i));
    }
    const offset = Math.atan2(x, y);
    let peak = 0;
    for (let i = first; i < last; i++) {
      const hz = (cycles[i+120] - cycles[i-120]) * rate / 240;
      const local = (sum[i+240] - sum[i-240]) / 480;
      const gain = fade((hz - 270) / 40) * Math.sqrt(2 * local * power);
      out[i] += gain * Math.sin(angle(i) + offset);
      peak = Math.max(peak, Math.abs(out[i]));
    }
    let before = 0, after = 0;
    for (const { windows } of notes) {
      for (const at of windows) {
        before += sum[at+960] - sum[at];
        for (let i = at; i < at+960; i++) after += out[i] ** 2;
      }
    }
    if (!(before > 0 && after > 0)) throw Error("Missing vowel energy");
    const scale = Math.min(1 / peak, Math.sqrt(before / after));
    for (let i = first; i < last; i++) {
      const distance = Math.min(i / rate - start, end - i / rate);
      out[i] = pcm[i] + fade((distance - .03) / .03) * (scale * out[i] - pcm[i]);
    }
  }
  return out;
}

function render(work, split, part) {
  const rows = JSON.parse(readFileSync(join(work, split + ".json")));
  const cases = grid(), output = {};
  for (let i = Number(part); i < rows.length; i += 4) {
    const { line, text, pitch, ms } = cases[i];
    if (text !== rows[i].text || pitch !== rows[i].pitch || ms !== rows[i].ms)
      throw Error("Unexpected melody");
    const { groups, cycles, windows } = measure(line);
    const speechCore = singVariants(line).speechCore.pcm;
    const upper = correct(speechCore, cycles, groups, "upper");
    const variants = { speechCore, upper,
      harmonic: resynthesize(upper, cycles, groups, 1),
      light: anchor(upper, cycles, groups, .03),
      strong: anchor(upper, cycles, groups, .10) };
    const metrics = {};
    for (const [name, pcm] of Object.entries(variants)) {
      if (pcm.length !== upper.length || !pcm.every(v => Math.abs(v) <= 1))
        throw Error("Invalid anchor render");
      metrics[name] = songMetrics(line, pcm, groups);
      writeFileSync(join(work, `${split}-${i}-${name}.f32`), pcm);
    }
    output[i] = { samples: upper.length, metrics, windows };
  }
  writeFileSync(join(work, `${split}-${part}-audio.json`), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  render(...process.argv.slice(2));
