// Render one strided shard. Only the oracle rows open the teacher cache.
import { readFileSync, writeFileSync } from "node:fs";
import { endianness } from "node:os";
import { isAbsolute, join } from "node:path";
import { frames, transitionDimensions } from "../contour.mjs";
import { parseDictionary } from "../english.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { renderVoice, renderWithProfile } from "../voice.mjs";
import { singCase, singingCases, sungMetrics } from "./crossover.mjs";
import { physicalNames, speakCase } from "./intervene.mjs";
import { prepare } from "./phones.mjs";

const [work, phase, part] = process.argv.slice(2);
if (!work || !isAbsolute(work) || !phase || !/^[a-zA-Z0-9_-]+$/.test(phase) ||
    !["0", "1", "2", "3"].includes(part) || endianness() !== "LE")
  throw Error("Expected an absolute work directory, phase, and part 0 to 3 on a little-endian host.");
const load = (path) => JSON.parse(readFileSync(join(work, path + ".json")));
const profiles = new Map();
function profile(name) {
  const key = /^w(?:0\d|1[0-5])$/.test(name) ? "out/" + name : "cache/adapted";
  if (!profiles.has(key)) profiles.set(key, load(key));
  return profiles.get(key);
}

let cache;
function teacherFrames(line, index) {
  const width = transitionDimensions + 43;
  if (!cache) {
    const buffer = readFileSync(join(work, "cache/probe.f32"));
    if (width !== 419 || buffer.length % (width * 4))
      throw Error("Expected complete rows of 419 little-endian floats.");
    cache = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4);
  }
  const oracle = new Map();
  const score = plan(line);
  const count = Math.ceil(Math.round(score.seconds * 24000) / 240);
  const active = frames(line, count, score.lead, score, 4);
  let frame = 0;
  function next() {
    while (true) {
      const { value, done } = active.next();
      if (done) return;
      frame++;
      if (value) return value;
    }
  }
  for (let k = 0; k < cache.length; k += width) {
    if (cache[k + width - 2] !== 775 + index) continue;
    const x = next();
    if (!x || cache[k + width - 1] !== frame || !x.every((v, j) => v === cache[k + j]))
      throw Error(`Mismatched oracle features in row ${index}, frame ${frame}.`);
    const kind = cache[k + width - 3];
    const bands = cache.subarray(k + transitionDimensions, k + width - 3);
    if (!Number.isInteger(kind) || kind < 0 || kind > 4 || !bands.every(Number.isFinite))
      throw Error("Invalid teacher spectrum or group.");
    oracle.set(frame, { kind, bands });
  }
  if (!oracle.size || next()) throw Error("Missing active frames in the oracle cache.");
  return oracle;
}

let dictionary, songs;
function score(row) {
  if (row.set === "song") {
    songs ??= singingCases();
    const song = songs[row.index];
    if (song?.text !== row.text) throw Error("Mismatched singing prompt.");
    return song.line;
  }
  if (row.set !== "benchmark")
    dictionary ??= parseDictionary(readFileSync(join(work, "cmudict.dict"), "utf8"));
  const options = row.set === "benchmark" ? {} : { dictionary };
  const { line, guesses } = speech(row.input ?? row.text, options);
  if (guesses.length) throw Error("Unexpected pronunciation fallback.");
  return line;
}

function teacherInput(text) {
  const words = new Set(text.toLowerCase().slice(0, -1).split(" "));
  const lexicon = [...words].map((word) => {
    if (!dictionary.has(word)) throw Error("Missing fresh dictionary entry for " + word);
    return [word, dictionary.get(word)];
  });
  return prepare({ text, lexicon, split: "probe" }).input;
}

function render(line, name, oracle) {
  if (name === "classic") return renderVoice(line, {});
  if (name === "shipping") return renderVoice(line, {}, "source");
  if (/^w(?:0\d|1[0-5])$/.test(name)) return speakCase(line, profile(name), "base");
  if (name !== "base" && !physicalNames.includes(name) && !oracle)
    throw Error("Expected an independent speech condition.");
  return speakCase(line, profile("base"), name, oracle);
}

const rows = load(phase);
const sets = ["screen", "develop", "benchmark", "probe", "heldout", "phrases", "song", "fresh", "oracle"];
const output = {};
for (let i = Number(part); i < rows.length; i += 4) {
  const row = rows[i];
  if (!sets.includes(row.set) || !Number.isSafeInteger(row.index) || row.index < 0 ||
      !Array.isArray(row.names) || new Set(row.names).size !== row.names.length)
    throw Error("Invalid search row " + i);
  const line = score(row);
  const oracle = row.set === "oracle" ? teacherFrames(line, row.index) : null;
  const result = { metrics: {} };
  if (row.set === "fresh") result.input = teacherInput(row.text);
  for (const name of row.names) {
    if (name === "teacher") continue;
    const song = row.set === "song";
    const start = performance.now();
    const pcm = song ? singCase(line, name) : render(line, name, oracle);
    const ms = performance.now() - start;
    if (oracle && name === "base") {
      const expected = renderWithProfile(line, {}, profile("base"), "projection");
      if (!Buffer.from(pcm.buffer).equals(Buffer.from(expected.buffer)))
        throw Error("The oracle control differs from the projection renderer.");
    }
    result.samples ??= pcm.length;
    let power = 0;
    for (const value of pcm) {
      if (!(Math.abs(value) <= 1)) throw Error("Invalid audio sample.");
      power += value * value;
    }
    if (!power || pcm.length !== result.samples) throw Error("Silent or unmatched takes.");
    const rms = Math.sqrt(power / pcm.length);
    result.metrics[name] = { ms, rms, ...(song ? sungMetrics(line, pcm) : {}) };
    writeFileSync(join(work, `${phase}-${i}-${name}.f32`), pcm);
  }
  if (!result.samples || (oracle && !result.metrics.base)) throw Error("Missing search take.");
  output[i] = result;
}
writeFileSync(join(work, `${phase}-${part}-audio.json`), JSON.stringify(output));
