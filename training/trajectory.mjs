import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { prepare } from "./phones.mjs";
import { speech } from "../speech.mjs";
import { render } from "../singer.mjs";
import {
  dimensions,
  contextDimensions,
  frames,
  predictor,
  shapeSpeech,
} from "../contour.mjs";
import { analyze, reconstruct } from "../trajectory.mjs";
import { plan, vowel } from "../plan.mjs";
import previous from "./initial-profile.mjs";
const [dir, pass, option] = process.argv.slice(2);
const context = option === "--context";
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
  if (context) {
    for (const row of source("extended"))
      training.push({ ...row, split: "train" });
    for (const row of source("novel")) unseen.push({ ...row, split: "novel" });
  }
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
  const selected = training || context ? null : read("search");
  const models =
    context && !training
      ? {
          previous: predictor(previous),
          expanded: predictor(read("expanded")),
          context: predictor(net),
        }
      : {};
  const errors = {};
  const vectors = [],
    bench = [];
  const inputs = context ? contextDimensions : dimensions;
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
    const score = plan(line);
    let phone = 0;
    const reference = Array.from(
      frames(line, count, 0.2, score, context ? 2 : 1),
      (x, j) => {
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
        else if (context) {
          // Compare predicted levels at consonants and within 30 ms of the
          // adjoining vowel edge. The teacher spectrum is only a scoring target.
          const { phones } = score;
          while (phones[phone].end <= t) phone++;
          const p = phones[phone];
          const prev = phones[phone - 1],
            next = phones[phone + 1];
          const edge =
            !(p.symbol in vowel) ||
            (prev?.linked && !(prev.symbol in vowel) && t - p.start < 0.03) ||
            (p.linked && !(next.symbol in vowel) && p.end - t < 0.03);
          const group = row.split === "test" ? "unseen" : "novel";
          const stats = (errors[group] ??= {});
          const bucket = (stats[edge ? "consonants" : "vowels"] ??= {
            frames: 0,
            previous: 0,
            expanded: 0,
            context: 0,
          });
          bucket.frames++;
          for (const [key, predict] of Object.entries(models)) {
            const y = predict(
              key === "context" ? x : x.subarray(0, dimensions),
            );
            for (let i = 0; i < 40; i++)
              bucket[key] += Math.abs(y[i] - band[i]) / 40;
          }
        }
        return band;
      },
    );
    if (training || context) continue;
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
    save("dimensions", {
      inputs,
      outputs: 40,
      prefix: dimensions,
      version: context ? 2 : 1,
    });
  } else if (context) {
    for (const split of Object.values(errors))
      for (const stats of Object.values(split))
        for (const key of Object.keys(models)) stats[key] /= stats.frames;
    save("transitions", errors);
  } else save("bench", bench);
} else throw Error("Expected prepare, features, or bench");
