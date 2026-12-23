// Learn how the teacher's spectrum moves relative to the nearby vowel.
// Fit only controlled /p/ examples, then check both a new carrier and the
// independent set of cached alignments used by the frozen base predictor.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { predictor } from "../contour.mjs";
import { cachedRows } from "./labial-cache.mjs";
import { drills, example } from "./labial-data.mjs";
import { applyLabial, basis, labial, nuclei, transitions, validateLabial } from "./labial.mjs";
import { shapeSource } from "./lab-source.mjs";
import { power } from "./phase-blend.mjs";
import { contrast, details } from "./phase-detail.mjs";
import { predictWide } from "./phase-wide.mjs";
import { correctBroad, smooth } from "./phone-broad.mjs";

const sides = ["onset", "coda"];
const fs = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const mean = a => a.reduce((s, x) => s+x, 0) / a.length;
const digest = data => createHash("sha256").update(data).digest("hex");
const zero = () => new Float64Array(41);

function reference(load) {
  const prior = predictor(load("prior/w12"));
  const first = predictWide(load("out/dynamic")), second = predictWide(load("out/broad-net"));
  const model = load("out/source"), config = { ...load("out/sources").d2, amount: 1.5 };
  if (config.mix) throw Error("Expected spectral compensation only");
  return inputs => {
    const base = inputs.map(prior);
    function spectrum(net) {
      const rows = net(inputs, base, 1);
      shapeSource(null, rows, inputs, model, config);
      return contrast(inputs, rows, details.m4);
    }
    return correctBroad(spectrum(first), spectrum(second), inputs, smooth.sm2);
  };
}

function envelope(row) {
  if (row?.length !== 40 || !row.every(Number.isFinite)) throw Error("Invalid aligned spectrum");
  const db = Float64Array.from(row, x => Math.max(-105, Math.min(0, x)));
  const level = 10 * Math.log10(power(db));
  // Reduce sensitivity to the harmonic grid with triangular smoothing.
  const features = zero();
  for (let b = 0; b < 40; b++) {
    for (let j = -2; j <= 2; j++)
      features[b] += (3 - Math.abs(j)) * (db[Math.max(0, Math.min(39, b+j))] - level) / 9;
  }
  features[40] = level;
  return features;
}

function errors(event, rows, teacher) {
  const diff = i => {
    const ref = envelope(teacher[i]);
    const heard = envelope(rows[i]);
    return ref.map((x, j) => x - heard[j]);
  };
  const interior = event.center.map(diff);
  const offset = fs(41, b => mean(interior.map(x => x[b])));
  return event.frames.map(({ i, k }) => ({ k, error: diff(i).map((x, b) => x - offset[b]) }));
}

// Normalize each knot within each token before pooling, so a long /p/
// contributes the same weight as a short one. Bound outliers at 12 dB.
export function observations(frames) {
  const knots = fs(8, zero), totals = new Float64Array(8);
  for (const { k, error } of frames) {
    if (error.length !== 41 || !error.every(Number.isFinite) || !(k >= 0 && k < 8))
      throw Error("Invalid transition observation");
    for (const [j, w] of basis(k)) {
      totals[j] += w;
      for (let b = 0; b <= 40; b++) knots[j][b] += w * Math.max(-12, Math.min(12, error[b]));
    }
  }
  return knots.map((x, j) => totals[j] ? x.map(v => v / totals[j]) : null);
}

export function fit(tokens) {
  const model = { version: 1 };
  for (const side of sides) {
    const group = tokens.filter(t => t.side === side);
    const values = model[side] = {};
    for (const key of ["pooled", ...nuclei]) {
      const selected = group.filter(t => key === "pooled" || t.nucleus === key);
      if (!selected.length) throw Error("Missing vowel context");
      values[key] = fs(8, k => {
        const available = selected.map(t => t.knots[k]).filter(Boolean);
        if (key === "pooled" && !available.length) throw Error("Unobserved transition knot");
        // Ridge shrinkage towards the shared trajectory, with the weight
        // of six examples. The shared trajectory shrinks towards no edit.
        return fs(41, b => {
          const total = available.reduce((s, x) => s + x[b], 0);
          const prior = key === "pooled" ? 0 : values.pooled[k][b];
          return Math.round(1000 * (total + 6 * prior) / (available.length + 6)) / 1000;
        });
      });
    }
  }
  return validateLabial(model);
}

function evaluate(corpus, predict, model) {
  const results = { onset: [], coda: [] };
  for (const { score, inputs, targets } of corpus) {
    const events = transitions(score);
    if (!events.length) continue;
    const reference = predict(inputs);
    for (const event of events) {
      const scores = { nucleus: event.nucleus };
      for (const [name, mode] of Object.entries({ sm2: null, ...labial })) {
        // Hold the vowel reference fixed while scoring each correction.
        // A short /pVp/ can put the other edge inside this reference.
        const rows = mode ? applyLabial([event], reference, model, mode) : reference;
        const frames = errors(event, rows, targets);
        scores[name] = {
          shape: mean(frames.map(({ error }) => mean(error.slice(0, 40).map(Math.abs)))),
          level: mean(frames.map(({ error }) => Math.abs(error[40]))),
        };
      }
      results[event.side].push(scores);
    }
  }
  return Object.fromEntries(sides.map(side => {
    const group = results[side];
    if (!group.length) throw Error("Missing evaluation context");
    const summary = { tokens: group.length };
    for (const name of ["sm2", ...Object.keys(labial)])
      summary[name] = { shape: mean(group.map(x => x[name].shape)), level: mean(group.map(x => x[name].level)) };
    return [side, summary];
  }));
}

function main(work, stage) {
  const rows = drills();
  const read = name => readFileSync(join(work, name));
  const load = name => JSON.parse(read(name + ".json"));
  const save = (name, data) => writeFileSync(join(work, name + ".json"), JSON.stringify(data));
  if (stage === "prepare") return save("manifest", rows);
  if (stage !== "fit" || JSON.stringify(load("manifest")) !== JSON.stringify(rows))
    throw Error("Unexpected labial training manifest");
  function* corpus(split) {
    for (const [i, row] of rows.entries()) {
      if (row.split !== split) continue;
      const bytes = read(i + "-teacher.f32");
      if (!bytes.length || bytes.length % 4) throw Error("Invalid teacher samples");
      const pcm = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
      yield example(row, load(i + "-alignment"), load(i + "-edges"), pcm);
    }
  }
  const predict = reference(load);
  const tokens = [];
  for (const { score, inputs, targets } of corpus("train")) {
    const base = predict(inputs);
    for (const event of transitions(score))
      tokens.push({ side: event.side, nucleus: event.nucleus, knots: observations(errors(event, base, targets)) });
  }
  for (const side of sides)
    for (const v of nuclei)
      if (tokens.filter(t => t.side === side && t.nucleus === v).length !== 12)
        throw Error("Unbalanced training examples");
  const model = fit(tokens);
  const validation = evaluate(corpus("validation"), predict, model);
  if (!sides.every(s => validation[s].tokens === 60)) throw Error("Incomplete held-out contexts");
  const cache = evaluate(cachedRows(work), predict, model);
  const report = { manifest: digest(read("manifest.json")), tokens: tokens.length, validation, cache,
    sha256: digest(JSON.stringify(model)), commit: process.env.GITHUB_SHA, run: process.env.GITHUB_RUN_ID };
  save("out/labial-model", model);
  save("out/labial-report", report);
  console.log(report);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  main(...process.argv.slice(2));
