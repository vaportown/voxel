// Fit signed acoustic differences *after* projection, mixing, and output
// filtering. Keep the teacher waveforms and rendered examples on the worker.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { rate } from "../tract.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { renderer } from "./shape-render.mjs";
import { drills, example } from "./stop-wave-data.mjs";
import {
  adjoint, applyWave, backwardStop, bands, boundaries, cap, decompose, points,
  prepareStop, regions, renderStop, sides, stops, symbols, validateWave, wave,
} from "./stop-wave.mjs";

const array = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
const table = fn => Object.fromEntries(symbols.map(s => [s, fn(s)]));
const matrix = fn => array(points, k => array(bands, b => fn(k, b)));
const blank = () => matrix(() => 0);
const clip = (x, bound) => Math.max(-bound, Math.min(bound, x));
const digest = x => createHash("sha256").update(JSON.stringify(x)).digest("hex");
const read = path => JSON.parse(readFileSync(path));
const write = (path, data) => writeFileSync(path, JSON.stringify(data));
const steps = 5;

function samples(file) {
  const bytes = readFileSync(file);
  if (!bytes.length || bytes.length % 4) throw Error("Incomplete waveform");
  const x = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  if (!x.every(Number.isFinite)) throw Error("Invalid sample");
  return x;
}

function warp(knots, time) {
  if (!knots) return time;
  let j = 1;
  while (j+1 < knots.length && knots[j][0] < time) j++;
  const [a, x] = knots[j-1], [b, y] = knots[j];
  return x + (y-x) * (time-a) / (b-a);
}

// Each cell follows its own clock. Never warp the PCM or change pitch.
// Compare sub-band energy to the level of the untouched vowel core.
export function windows(pcm, event, knots) {
  const index = t => Math.max(0, Math.min(pcm.length, Math.ceil(warp(knots, t)*rate)));
  const { vowelStart: a, vowelEnd: b } = event;
  const lo = index(a+.35*(b-a)), hi = index(a+.65*(b-a));
  if (hi <= lo) throw Error("Empty vowel reference");
  let power = 0;
  for (let i = lo; i < hi; i++) power += pcm[i]**2;
  const reference = Math.max(1e-8, power/(hi-lo));
  const windows = Array(points);
  const parts = boundaries(event);
  const start = index(parts[0][0]), end = index(parts.at(-1)[1]);
  for (const [left, right, from, count] of parts) {
    let first = index(left);
    for (let j = 0; j < count; j++) {
      const last = index(j === count-1 ? right : left+(right-left)*(j+1)/count);
      if (last <= first) throw Error("Empty stop interval");
      windows[from+j] = [first-start, last-start];
      first = last;
    }
  }
  return { start, end, windows, reference };
}

export function measure(pcm, clock) {
  const { start, end, windows, reference } = clock;
  const channels = decompose(pcm, start, end);
  const powers = matrix((k, b) => {
    const [l, r] = windows[k];
    let p = 0;
    for (let i = l; i < r; i++) p += channels[b][i]**2;
    // A -48 dB floor relative to the vowel limits sensitivity to silence.
    return p + (r-l)*reference*10**-4.8;
  });
  const values = matrix((k, b) => {
    const [l, r] = windows[k];
    return 10*Math.log10(powers[k][b] / ((r-l)*reference));
  });
  return { values, backward(gradient) {
    for (const [k, [l, r]] of windows.entries()) {
      for (let b = 0; b < bands; b++) {
        const slope = gradient[k][b] * 20/Math.LN10 / powers[k][b];
        for (let i = l; i < r; i++) channels[b][i] *= slope;
      }
    }
    return adjoint(channels);
  } };
}

// Each quartet gives six unordered pairs in the same carrier and vowel.
// Average the Huber gradients over opponents. Common errors cancel.
export function differences(items, visit) {
  if (items.length !== 4 || items.some((v, j) => v.stop !== symbols[j] ||
      v.nucleus !== items[0].nucleus || v.side !== items[0].side))
    throw Error("Expected a matched quartet");
  const gradients = items.map(blank);
  for (let i = 0; i < items.length; i++) {
    for (let j = i+1; j < items.length; j++) {
      const a = items[i], b = items[j];
      for (let k = 0; k < points; k++) {
        for (let h = 0; h < bands; h++) {
          const predicted = a.values[k][h]-b.values[k][h];
          const truth = a.target[k][h]-b.target[k][h];
          const residual = predicted-truth;
          const slope = clip(residual, 10)/3;
          gradients[i][k][h] += slope;
          gradients[j][k][h] -= slope;
          visit?.(a.stop+b.stop, k, residual);
        }
      }
    }
  }
  return gradients;
}

export function fit(groups) {
  if (!groups.length) throw Error("No training groups");
  let curve = table(blank), first;
  for (let pass = 0; pass < steps; pass++) {
    const total = table(blank);
    for (const group of groups) {
      const batch = group.map(record => {
        const { pcm, patch, stop, clock } = record;
        const out = pcm.slice();
        renderStop(pcm, out, patch, curve[stop]);
        return { ...record, out, ...measure(out, clock) };
      });
      for (const [i, gradient] of differences(batch).entries()) {
        const { stop, patch, out, backward } = batch[i];
        const gain = backwardStop(patch, curve[stop], out, backward(gradient));
        const sum = total[stop];
        for (let k = 0; k < points; k++)
          for (let b = 0; b < bands; b++) sum[k][b] += gain[k][b];
      }
    }
    // Damped full-batch descent with a quadratic prior on log gain.
    curve = table(s => matrix((k, b) => {
      const x = curve[s][k][b];
      const gradient = total[s][k][b]/groups.length + .12*x;
      return Math.round(1000 * clip(x - .65*clip(gradient, 5), cap(k)))/1000;
    }));
    if (!pass) first = curve;
  }
  return { first, final: curve };
}

function validate(groups, side, fit) {
  const metrics = { tokens: groups.length*4 };
  for (const [name, mode] of Object.entries({ sm2: null, ...wave })) {
    const sums = {}, counts = {};
    function add(key, error) {
      sums[key] = (sums[key] ?? 0) + Math.abs(error);
      counts[key] = (counts[key] ?? 0) + 1;
    }
    for (const group of groups) {
      const batch = group.map(record => {
        const { pcm, event, clock } = record;
        const out = mode ? applyWave(pcm, [event], { [side]: fit }, mode) : pcm;
        return { ...record, values: measure(out, clock).values };
      });
      differences(batch, (pair, k, residual) => {
        add("combined", residual);
        add(regions[k < 3 ? 0 : k < 7 ? 1 : 2], residual);
        add(pair, residual);
      });
    }
    metrics[name] = Object.fromEntries(Object.keys(sums).map(key => [key, sums[key]/counts[key]]));
  }
  return metrics;
}

function render(work, rows, worker) {
  const voice = renderer(work);
  for (let i = worker; i < rows.length; i += 4) {
    const file = suffix => join(work, i+suffix);
    const pcm = samples(file("-teacher.f32"));
    const { line, score, knots } = example(rows[i], read(file("-alignment.json")), read(file("-edges.json")), pcm);
    const [event] = stops(score);
    write(file("-target.json"), measure(pcm, windows(pcm, event, knots)).values);
    const baseline = voice("sm2", line);
    writeFileSync(file("-render.f32"), Buffer.from(baseline.buffer, baseline.byteOffset, baseline.byteLength));
  }
}

function train(work, rows, side) {
  const sets = { train: [], validation: [] };
  for (let j = 0; j < rows.length; j += 4) {
    if (rows[j].side !== side) continue;
    const split = rows[j].split;
    sets[split].push(array(4, h => {
      const i = j+h, row = rows[i];
      const score = plan(speech(row.text).line);
      const [event] = stops(score);
      const pcm = samples(join(work, i+"-render.f32"));
      const target = read(join(work, i+"-target.json"));
      const clock = windows(pcm, event), patch = prepareStop(pcm, event);
      if (row.split !== split || pcm.length !== Math.round(score.seconds*rate) ||
          clock.start !== patch.start || clock.end !== patch.end)
        throw Error("Unexpected example clock or split");
      return { ...event, event, pcm, patch, target, clock };
    }));
  }
  if (sets.train.length !== 45 || sets.validation.length !== 15) throw Error("Incomplete stop training data");
  const model = fit(sets.train);
  return { model, validation: validate(sets.validation, side, model) };
}

function identity(side, rows) {
  return { side, manifest: digest(rows), run: process.env.GITHUB_RUN_ID, commit: process.env.GITHUB_SHA };
}

function publish(work, results) {
  const model = validateWave({ version: 1, onset: results.onset.model, coda: results.coda.model });
  const validation = Object.fromEntries(sides.map(s => [s, results[s].validation]));
  const report = { tokens: 360, ...identity("both", drills()), steps, validation, sha256: digest(model) };
  mkdirSync(join(work, "out"), { recursive: true });
  write(join(work, "out/stop-wave-model.json"), model);
  write(join(work, "out/stop-wave-report.json"), report);
  console.log(JSON.stringify(report));
}

export function collect(root, count) {
  if (count !== 2) throw Error("Expected onset and coda shards");
  const rows = drills(), results = {};
  for (const [part, side] of sides.entries()) {
    const slice = read(join(root, "slice-phase-wavefit-"+part, "fit.json"));
    const expected = identity(side, rows.filter(r => r.side === side));
    if (JSON.stringify(slice.header) !== JSON.stringify(expected) || slice.result.validation.tokens !== 60)
      throw Error("Wrong waveform shard");
    results[side] = slice.result;
  }
  publish(join(root, "slice-phase-wavefit-0"), results);
}

function main(work, stage, arg, count) {
  if (stage === "collect") return collect(work, Number(arg));
  const file = join(work, "manifest.json");
  if (stage === "render" && ["0", "1", "2", "3"].includes(arg)) return render(work, read(file), Number(arg));
  if (!["1", "2"].includes(count) || !["0", "1"].includes(arg) || Number(arg) >= Number(count))
    throw Error("Expected one or two waveform shards");
  const side = sides[Number(arg)];
  const rows = drills().filter(row => count === "1" || row.side === side);
  if (stage === "prepare") return write(file, rows);
  if (stage !== "fit" || digest(read(file)) !== digest(rows)) throw Error("Unexpected waveform manifest");
  if (count === "1")
    return publish(work, Object.fromEntries(sides.map(s => [s, train(work, rows, s)])));
  mkdirSync(join(work, "partial"), { recursive: true });
  write(join(work, "partial/fit.json"), { header: identity(side, rows), result: train(work, rows, side) });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  main(...process.argv.slice(2));
