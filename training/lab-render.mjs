// Offline evaluation on immutable cached weights. The speech path shares the
// score, excitation defaults, and projection filter with the phrase control.
import { readFileSync, writeFileSync } from "node:fs";
import { join, isAbsolute } from "node:path";
import { frames, predictor, gestureMix } from "../contour.mjs";
import { parseDictionary } from "../english.mjs";
import { color, excitation } from "../quality.mjs";
import { Singer } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { SpectralStream } from "../trajectory.mjs";
import { renderVoice, renderWithProfile } from "../voice.mjs";
import { correct } from "./lab-predict.mjs";
import { shapeSource } from "./lab-source.mjs";
import { singVariants, songCases, songNames } from "./lab-song.mjs";
import { matchStopClock } from "./place-clock.mjs";
import { markWords } from "./nuclei.mjs";
import { obstruents } from "./protect.mjs";
import { prepare } from "./phones.mjs";
import { pathToFileURL } from "node:url";

export function renderer(work, transform) {
  const load = (key) => JSON.parse(readFileSync(join(work, key + ".json")));
  const base = load("cache/adapted");
  const predict = predictor(base);
  let variants, residual, sources, sourceModel, incumbent;
  return (name, line, voice = {}) => {
    if (name === "classic") return renderVoice(line, voice);
    if (name === "shipping") return renderVoice(line, voice, "source");
    if (name === "incumbent")
      return renderWithProfile(line, voice, incumbent ??= load("prior/w12"), "projection");
    const source = new Singer(line, voice);
    source.excite = excitation(0);
    const score = source.score;
    const inputs = [...frames(line, Math.ceil(source.frames / 240), score.lead, score, 4)];
    const baseline = () => inputs.map(predict);
    let rows;
    if (transform && name !== "base" && !/^(?:[rcw]\d\d|[eds]\d)$/.test(name)) {
      const result = transform(name, source, inputs, baseline, line);
      if (result instanceof Float32Array) return result;
      rows = result;
    } else rows = baseline();
    if (/^[rcw]\d\d$/.test(name)) {
      variants ??= load("out/variants");
      correct(rows, inputs, residual ??= load("out/residual"), variants[name]);
    } else if (/^[eds]\d$/.test(name)) {
      sources ??= load("out/sources");
      shapeSource(source, rows, inputs, sourceModel ??= load("out/source"), sources[name]);
    } else if (name !== "base" && !transform) throw Error("Unknown candidate");
    function* targets() {
      const shape = color(source);
      for (const [i, row] of rows.entries())
        yield inputs[i] ? shape(row, i * 240) : row;
    }
    const stream = new SpectralStream(source, targets(), gestureMix(score.phones), true);
    const pcm = new Float32Array(stream.frames);
    stream.read(pcm);
    return pcm;
  };
}

export function main(work, phase, part, factory = renderer) {
  if (!isAbsolute(work) || !["develop", "regression", "lyrics", "fresh"].includes(phase) ||
      !["0", "1", "2", "3"].includes(part)) throw Error("Expected a lab shard");
  const rows = JSON.parse(readFileSync(join(work, phase + ".json")));
  const dictionary = parseDictionary(readFileSync(join(work, "cmudict.dict"), "utf8"));
  const songs = phase === "lyrics" ? songCases() : null;
  const render = songs ? null : factory(work);
  const output = {};
  for (let i = +part; i < rows.length; i += 4) {
    const row = rows[i];
    const item = output[i] = { metrics: {} };
    let line, variants;
    if (songs) {
      const c = songs[i];
      if (c.text !== row.text || c.pitch !== row.pitch || c.ms !== row.ms ||
          row.names.join() !== songNames.join()) throw Error("Wrong singing grid");
      variants = singVariants(c.line);
    } else {
      const options = row.set === "benchmark" ? {} : { dictionary };
      if (row.set === "pace") options.speed = row.speed;
      // The scoring text can omit dictionary variant numbers and compound hyphens.
      const text = row.input ?? row.text;
      const planned = speech(text, options);
      if (planned.guesses.length) throw Error("Unverified pronunciation");
      line = row.names.includes("nj1") ? markWords(planned.line, text, options.dictionary) : planned.line;
      if (row.clock !== undefined) {
        if (phase !== "fresh" || row.set !== "listening") throw Error("Unexpected paired clock");
        const anchor = speech(row.clock, options);
        if (anchor.guesses.length) throw Error("Unverified clock pronunciation");
        line = matchStopClock(anchor.line, line, row.place);
      }
      if (phase === "fresh") {
        const words = new Set(text.slice(0, -1).toLowerCase().split(" "));
        const lexicon = [...words].map((w) => [w, dictionary.get(w)]);
        item.input = prepare({ text, lexicon, split: "probe" }).input;
      }
    }
    const protect = row.names.includes("pr1");
    if (protect) item.obstruents = obstruents(line);
    // In fresh comparisons the dry sources have their own scores.
    // In regression, render them privately for the corresponding decoder.
    const paired = row.names.includes("nj1");
    for (const requested of row.names) {
      if (requested === "teacher" || ["pr2", "pr3"].includes(requested)) continue;
      if (requested === "pr1" && !paired) continue;
      if (phase === "fresh" && ["nj1", "pr1", "vc1", "vc0"].includes(requested)) continue;
      const name = requested === "nj1" ? "nj0"
        : requested === "vc1" || requested === "pr1" ? "fd1" : requested;
      if (!/^[a-zA-Z0-9]+$/.test(name)) throw Error("Invalid variant name");
      const start = performance.now();
      const pcm = songs ? variants[name].pcm : render(name, line);
      const ms = performance.now() - start;
      item.samples ??= pcm.length;
      let sum = 0, peak = 0, rail = 0;
      for (const s of pcm) {
        sum += s * s;
        peak = Math.max(peak, Math.abs(s));
        if (Math.abs(s) >= 0.999) rail++;
      }
      if (!(sum > 0 && peak <= 1) || pcm.length !== item.samples) throw Error("Invalid take");
      item.metrics[name] = { peak, rail, rms: Math.sqrt(sum / pcm.length),
        ...(songs ? variants[name].metrics : { ms }) };
      writeFileSync(join(work, `${phase}-${i}-${name}.f32`), pcm);
    }
  }
  writeFileSync(join(work, `${phase}-${part}-audio.json`), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") {
    console.log(JSON.stringify(songCases().map(({ text, pitch, ms }, index) =>
      ({ set: "lyrics", index, text, pitch, ms, names: songNames }))));
  } else main(...process.argv.slice(2));
}
