// Transfer one target envelope through the same three-pass projection on
// every carrier. No consonant or transient bypass supplies teacher audio.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { parseDictionary } from "../english.mjs";
import { analyze, SpectralStream } from "../trajectory.mjs";
import { prepare } from "./phones.mjs";

const rate = 24000;
const read = (path) => JSON.parse(readFileSync(path));

function prompts(work) {
  const dictionary = parseDictionary(readFileSync(join(work, "cmudict.dict"), "utf8"));
  return read(new URL("unseen.json", import.meta.url)).map(({ text }) => {
    const lexicon = text.slice(0, -1).toLowerCase().split(" ").map((word) => {
      if (!dictionary.has(word)) throw Error("Missing dictionary word " + word);
      return [word, dictionary.get(word)];
    });
    const { input } = prepare({ text, lexicon, split: "probe" });
    return { text, input };
  });
}

// Integrate pitch from an arbitrary starting phase. Crossfade between noise
// and a train of fractional impulses as voicing changes. Smooth the pulses
// and remove DC. A separate high-frequency noise floor remains while voiced.
export function carriers(length, { start, step, hz }, seed = 421) {
  if (!(length > 0 && start >= 0 && step > 0 && hz.length > 0) ||
      !hz.every((f) => f === 0 || (f >= 60 && f <= 600)))
    throw Error("Invalid pitch or voicing track");
  const noise = new Float32Array(length), pulse = new Float32Array(length);
  let phase = 0, delayed = 0, smooth = 0, dc = 0, prior = 0;
  for (let i = 0; i < length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    const x = seed / 2147483648;
    noise[i] = 0.1 * x;
    const position = (i / rate - start) / step;
    const index = Math.floor(position), u = position - index;
    const a = hz[index] ?? 0, b = hz[index + 1] ?? 0;
    const voiced = (a ? 1 - u : 0) + (b ? u : 0);
    const f = a && b ? a + (b - a) * u : a || b;
    let impulse = delayed;
    delayed = 0;
    phase += f / rate;
    if (phase >= 1) {
      phase--;
      const fraction = phase * rate / f;
      impulse += fraction;
      delayed = 1 - fraction;
    }
    smooth = 0.54 * smooth + 0.46 * impulse;
    dc += 0.015 * (smooth - dc);
    const buzz = -(smooth - dc) + 0.002 * x + 0.008 * (x - prior);
    pulse[i] = noise[i] + voiced * (buzz - noise[i]);
    prior = x;
  }
  return { noise, pulse };
}

export function project(input, targets) {
  let position = 0;
  const source = {
    frames: input.length,
    read(out) {
      out.set(input.subarray(position, position + out.length));
      position += out.length;
      return out.length;
    },
  };
  const stream = new SpectralStream(source, targets.values(), null, true);
  const pcm = new Float32Array(input.length);
  if (stream.read(pcm) !== pcm.length || !pcm.every((x) => Math.abs(x) <= 1))
    throw Error("Invalid envelope projection");
  return pcm;
}

// Count the same target bands for every reconstruction, including noise.
export function compare(pcm, targets) {
  const actual = analyze(pcm);
  if (actual.length !== targets.length) throw Error("Mismatched envelope frames");
  let error = 0, count = 0;
  for (const [i, frame] of targets.entries()) {
    for (let j = 0; j < frame.length; j++) {
      if (frame[j] > -80) {
        error += Math.abs(frame[j] - actual[i][j]);
        count++;
      }
    }
  }
  if (!count) throw Error("No bands above the measurement floor");
  return { bandMaeDb: error / count, bands: count };
}

function render(work, phase, part) {
  if (phase !== "oracle" || !["0", "1", "2", "3"].includes(part))
    throw Error("Expected an oracle shard");
  const tracks = read(join(work, "oracle-f0.json"));
  const output = {};
  for (let i = Number(part); i < tracks.length; i += 4) {
    const path = (name) => join(work, `oracle-${i}-${name}.f32`);
    const bytes = readFileSync(path("teacher"));
    const original = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    const targets = analyze(original);
    const inputs = { self: original, ...carriers(original.length, tracks[i], 421 + i) };
    const metrics = { teacher: compare(original, targets) };
    for (const [name, input] of Object.entries(inputs)) {
      const pcm = project(input, targets);
      writeFileSync(path(name), pcm);
      metrics[name] = compare(pcm, targets);
    }
    output[i] = { samples: original.length, metrics };
  }
  writeFileSync(join(work, `oracle-${part}-audio.json`), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[3] === "prepare") console.log(JSON.stringify(prompts(process.argv[2])));
  else render(...process.argv.slice(2));
}
