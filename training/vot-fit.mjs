// Learn the interval between the release burst and the first periodic cycles
// from the final audio. Keep the aligner's prior separate from the detector.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { rate } from "../tract.mjs";
import { nuclei } from "./labial.mjs";
import { prepare as phones } from "./phones.mjs";
import { renderer } from "./shape-render.mjs";
import { example } from "./stop-wave-data.mjs";
import { detect } from "./vot-detect.mjs";
import { advances, delays, events, patch, prepare, symbols, validate, vot } from "./vot.mjs";

const digest = data => createHash("sha256").update(JSON.stringify(data)).digest("hex");
const read = path => JSON.parse(readFileSync(path));
const write = (path, data) => writeFileSync(path, JSON.stringify(data));
const table = fn => Object.fromEntries(symbols.map(s => [s, fn(s)]));
const mean = xs => xs.reduce((a,b) => a+b, 0)/xs.length;
const round = x => Math.round(x*1000)/1000;
export const grid = advances.flatMap(advance => delays.map(delay => ({ advance, delay })));

export function drills() {
  const rows = [];
  for (const [c, frame] of [["m", "_ /ɪz/ /hɪɹ/."], ["v", "/aɪ/ /noʊ/ _."],
    ["n", "/du/ /ju/ _ /ɔɹ/ /noʊ/?"], ["l", "/hu/ /sɛd/ _?"]]) {
    for (const nucleus of nuclei) for (const stop of symbols) {
      const text = frame.replace("_", "/ˈ" + stop + nucleus + "." + c + "ən/");
      const split = c === "l" ? "validation" : "train";
      rows.push({ ...phones({ text, split }), side: "onset", nucleus, stop });
    }
  }
  return rows;
}

export function measure(pcm, event) {
  const region = prepare(pcm, event);
  const out = pcm.slice();
  return grid.map(point => {
    out.set(pcm.subarray(region.first, region.limit), region.first);
    patch(pcm, out, region, point, vot.vt1);
    const mark = detect(out, event);
    if (!mark) return null;
    return { lag: mark.lag, burst: mark.burst, voice: mark.voice };
  });
}

function render(work, rows, worker) {
  const synth = renderer(work);
  for (let i = worker; i < rows.length; i += 4) {
    const file = suffix => join(work, i+suffix);
    const bytes = readFileSync(file("-teacher.f32"));
    if (!bytes.length || bytes.length % 4) throw Error("Incomplete teacher samples");
    const x = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length/4);
    if (!x.every(Number.isFinite)) throw Error("Invalid sample");
    const { line, score, knots } = example(rows[i], read(file("-alignment.json")), read(file("-edges.json")), x);
    const [e] = events(score);
    if (!e || e.stop !== rows[i].stop) throw Error("Unexpected stop");
    const clock = {};
    for (const k of ["start", "release", "finish", "vowelStart", "vowelEnd"]) {
      const at = knots.find(([a]) => Math.abs(a-e[k]) < 1e-6);
      if (!at) throw Error("Unknown time in teacher alignment");
      clock[k] = at[1];
    }
    const pcm = synth("sm2", line);
    if (pcm.length !== Math.round(score.seconds*rate)) throw Error("Mismatched sample count");
    write(file("-lag.json"), { key: digest(rows[i]), target: detect(x, clock), grid: measure(pcm, e) });
  }
}

// Freeze the denominator before fitting. Missing detections after editing
// receive the maximum error on the same set of matched observations.
const penalty = 120;
function error(r, j) {
  return r.grid[j] ? Math.min(penalty, Math.abs(r.grid[j].lag-r.target.lag)) : penalty;
}
function matched(rows, symbol) {
  const all = rows.filter(r => r.stop === symbol);
  const common = all.filter(r => r.target && r.grid[0]);
  if (!all.length || common.length < .6*all.length) throw Error("Insufficient detections for "+symbol);
  return { all, common };
}
export function fit(rows) {
  if (rows.some(r => r.split !== "train")) throw Error("Unexpected training split");
  return validate({ version: 1, ...table(s => {
    const { common } = matched(rows, s);
    const cost = grid.map(({ advance, delay }, j) =>
      mean(common.map(r => error(r, j))) + .045*Math.abs(advance) + .06*Math.abs(delay));
    return grid[cost.indexOf(Math.min(...cost))];
  }) });
}

export function report(rows, model) {
  const modes = { sm2: {}, ...vot };
  const counts = table(s => {
    const { all, common } = matched(rows, s);
    return { tokens: all.length, teacher: all.filter(r => r.target).length,
      sm2: all.filter(r => r.grid[0]).length, matched: common.length,
      teacherLag: round(mean(common.map(r => r.target.lag))) };
  });
  const output = { tokens: rows.length, counts };
  for (const [name, mode] of Object.entries(modes)) {
    const errors = [];
    const values = table(s => {
      const { common } = matched(rows, s);
      const i = grid.findIndex(p => p.advance === (mode.release ? model[s].advance : 0)
        && p.delay === (mode.voice ? model[s].delay : 0));
      const dist = common.map(r => error(r, i));
      errors.push(...dist);
      const ok = common.filter(r => r.grid[i]);
      const avg = fn => ok.length ? round(mean(ok.map(fn))) : null;
      return { measured: ok.length, mae: round(mean(dist)), lag: avg(r => r.grid[i].lag),
        burstShift: avg(r => r.grid[i].burst-r.grid[0].burst),
        voiceShift: avg(r => r.grid[i].voice-r.grid[0].voice) };
    });
    output[name] = { mae: round(mean(errors)), ...values };
  }
  return output;
}

function validateRow(row, item) {
  const valid = m => m === null || (Number.isInteger(m.burst) && m.burst >= 0 &&
    Number.isInteger(m.lag) && m.lag > 0 && m.lag < 150 && m.voice === m.burst+m.lag);
  if (item.key !== digest(row) || !valid(item.target) || !Array.isArray(item.grid) ||
      item.grid.length !== grid.length || !item.grid.every(valid)) throw Error("Mismatched result");
  return { ...row, ...item };
}

function publish(work, data) {
  const rows = drills();
  mkdirSync(join(work, "out"), { recursive: true });
  const train = data.filter(r => r.split === "train");
  const test = data.filter(r => r.split === "validation");
  const model = fit(train);
  const summary = { run: process.env.GITHUB_RUN_ID, commit: process.env.GITHUB_SHA,
    sha256: digest(model), manifest: digest(rows), tokens: train.length,
    training: report(train, model), validation: report(test, model) };
  write(join(work, "out/vot-model.json"), model);
  write(join(work, "out/vot-report.json"), summary);
  console.log(JSON.stringify({ model, summary }));
}

function header(part) {
  return { part, run: process.env.GITHUB_RUN_ID, commit: process.env.GITHUB_SHA };
}

export function collect(work, count) {
  if (count !== 2) throw Error("Expected two timing shards");
  const path = i => join(work, "slice-phase-votfit-"+i);
  const shards = [0,1].map(i => {
    const chunk = read(join(path(i), "measurements.json"));
    if (digest(chunk.header) !== digest(header(i)) || chunk.items.length !== 90)
      throw Error("Unexpected timing shard");
    return chunk.items;
  });
  publish(path(0), drills().map((row,i) => validateRow(row, shards[i%2][i>>1])));
}

function main(work, stage, arg, count) {
  if (stage === "collect") return collect(work, Number(arg));
  const file = join(work, "manifest.json");
  if (stage === "render" && ["0","1","2","3"].includes(arg)) return render(work, read(file), Number(arg));
  if (!["1","2"].includes(count) || !["0","1"].includes(arg) || Number(arg) >= Number(count))
    throw Error("Invalid timing shard");
  const rows = drills().filter((_,i) => i % Number(count) === Number(arg));
  if (stage === "prepare") return write(file, rows);
  if (stage !== "fit" || digest(rows) !== digest(read(file))) throw Error("Unexpected timing prompts");
  const items = rows.map((_,i) => read(join(work, i+"-lag.json")));
  const data = rows.map((row,i) => validateRow(row, items[i]));
  if (count === "1") return publish(work, data);
  mkdirSync(join(work, "partial"), { recursive: true });
  write(join(work, "partial/measurements.json"), { header: header(Number(arg)), items });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  main(...process.argv.slice(2));
