import { readFileSync, writeFileSync } from "node:fs";
import { endianness } from "node:os";
import { join } from "node:path";
import { shapeSpeech } from "../contour.mjs";
import { plan } from "../plan.mjs";
import { rate, render } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { renderWithProfile } from "../voice.mjs";
import previous from "./initial-profile.mjs";

const dir = process.argv[2];
if (!dir) throw Error("Usage: node training/compare.mjs <dir>");
const read = (path) => JSON.parse(readFileSync(path));
const corpus = (name) => read(new URL(name + ".json", import.meta.url));
const expanded = read(join(dir, "expanded.json"));
const context = read(join(dir, "contour.json"));
const key = (text) => text.toLowerCase().replace(/[^a-z ]/g, "");
const seen = new Set(
  [...corpus("conversation"), ...corpus("extended")].map(({ text }) =>
    key(text),
  ),
);

function melody(line) {
  const notes = [55, 59, 62, 60, 57, 59, 64, 62, 67, 64, 62, 59];
  return line.flatMap(([, , ipa], i) => {
    const pitch = notes[i % notes.length];
    if (i === line.length - 1) return [[pitch, 0.48, ipa]];
    if (i % 6 === 2)
      return [
        [pitch, 0.26, ipa],
        [pitch - 2, 0.2, "-"],
      ];
    return [[pitch, i % 2 ? 0.28 : 0.34, ipa]];
  });
}

for (const split of ["unseen", "novel"]) {
  const rows = corpus(split).map(({ text }, index) => {
    if (seen.has(key(text))) throw Error("Repeated sentence " + text);
    seen.add(key(text));
    const { line, guesses } = speech(text);
    if (guesses.length) throw Error("Unknown words in " + text);
    const song = melody(line);
    const spoken = render(line);
    const speechFrames = Math.round(plan(line).seconds * rate);
    const songFrames = Math.round(plan(song).seconds * rate);
    const files = {};
    function save(name, pcm, frames) {
      const file = split + "-" + index + "-" + name + ".f32";
      if (
        !(pcm instanceof Float32Array) ||
        !frames ||
        pcm.length !== frames ||
        !pcm.every(Number.isFinite)
      )
        throw Error("Invalid PCM for " + file);
      const bytes = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength);
      writeFileSync(
        join(dir, file),
        endianness() === "LE" ? bytes : bytes.swap32(),
      );
      files[name] = file;
    }
    save("previous", shapeSpeech(line, spoken, previous), speechFrames);
    save("expanded", shapeSpeech(line, spoken, expanded), speechFrames);
    save("context", shapeSpeech(line, spoken, context), speechFrames);
    save("drySong", render(song), songFrames);
    save("expandedSong", renderWithProfile(song, {}, expanded), songFrames);
    save("contextSong", renderWithProfile(song, {}, context), songFrames);
    return { text, files };
  });
  writeFileSync(join(dir, split + "-bench.json"), JSON.stringify(rows));
}
