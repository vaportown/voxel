import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { prepare } from "./phones.mjs";
import { speech } from "../speech.mjs";
import { render } from "../singer.mjs";
import { dimensions, frames, shapeSpeech } from "../contour.mjs";
import { analyze, reconstruct } from "../trajectory.mjs";
const [dir, pass] = process.argv.slice(2);
const read = (name) => JSON.parse(readFileSync(join(dir, name + ".json")));
const save = (name, obj) =>
  writeFileSync(join(dir, name + ".json"), JSON.stringify(obj));
const source = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const load = (name) => {
  const data = readFileSync(join(dir, name + ".f32"));
  return new Float32Array(data.buffer, data.byteOffset, data.length / 4);
};
function store(name, pcm) {
  if (!pcm.length || !pcm.every(Number.isFinite))
    throw Error("Invalid output for " + name);
  const file = name + ".f32";
  writeFileSync(join(dir, file), pcm);
  return file;
}
if (pass === "prepare") {
  const training = source("conversation").filter((r) => r.split === "train");
  const unseen = source("unseen").map((row) => ({ ...row, split: "test" }));
  const rows = [...training, ...unseen].map(prepare);
  if (
    new Set(rows.map((r) => r.text.toLowerCase().slice(0, -1))).size !==
    rows.length
  )
    throw Error("Repeated sentence");
  save("manifest", rows);
} else if (pass === "features" || pass === "bench") {
  const training = pass === "features";
  const net = training ? null : read("contour");
  const selected = training ? null : read("search");
  const vectors = [],
    bench = [];
  for (const [i, row] of read("manifest").entries()) {
    if ((row.split === "train") !== training) continue;
    const { text } = row;
    const { line } = speech(text);
    const teacher = load(i + "-teacher");
    const target = analyze(teacher);
    // Piecewise linear warp. Only the reference experiment and training
    // see teacher time. Each knot is a syllable or a vowel boundary.
    const spans = read(i + "-alignment");
    if (spans.length !== line.length) throw Error("Syllable count changed");
    const knots = [];
    let at = 0.2;
    for (const [j, [, d, , { onset, coda }]] of line.entries()) {
      const [start, a, b, end] = spans[j];
      if (onset) knots.push([at, start]);
      knots.push([at + onset, a], [at + d - coda, b]);
      if (coda) knots.push([at + d, end]);
      at += d;
    }
    let k = 0;
    const count = Math.ceil(Math.round(at * 24000) / 240);
    const reference = Array.from(frames(line, count), (x, j) => {
      if (x === null) return new Float32Array(40).fill(-120);
      const t = j * 0.01;
      while (k + 2 < knots.length && knots[k + 1][0] <= t) k++;
      const [l, a] = knots[k],
        [r, b] = knots[k + 1];
      if (!(r > l)) throw Error("Unexpected alignment knot");
      const time = a + ((b - a) * (t - l)) / (r - l);
      const band =
        target[
          Math.min(target.length - 1, Math.max(0, Math.round(time * 100)))
        ];
      if (training) vectors.push(...x, ...band);
      return band;
    });
    if (training) continue;
    const pcm = render(line);
    const tuned = speech(text, selected.speech).line;
    const variant = render(tuned, selected.voice);
    const files = {
      teacher: i + "-teacher.f32",
      baseline: store(i + "-baseline", pcm),
      search: store(i + "-search", variant),
      reference: store(i + "-reference", reconstruct(pcm, reference)),
      predicted: store(i + "-predicted", shapeSpeech(line, pcm, net)),
      combined: store(i + "-combined", shapeSpeech(tuned, variant, net)),
    };
    bench.push({ text, files });
  }
  if (training) {
    store("examples", Float32Array.from(vectors));
    save("dimensions", { inputs: dimensions, outputs: 40 });
  } else save("bench", bench);
} else throw Error("Expected prepare, features, or bench");
