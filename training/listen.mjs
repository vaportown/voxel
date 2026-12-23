// Listen to the same performance twice at matched RMS, with a one-second pause.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { songs } from "../examples.mjs";
import { parseScore } from "../score.mjs";
import { render, rate } from "../singer.mjs";
import { wav } from "../wav.mjs";

const [dir, option] = process.argv.slice(2);
function pair(name, dry, wet) {
  if (dry.length !== wet.length)
    throw Error("The performances differ in length");
  const power = (x) => x.reduce((sum, v) => sum + v * v, 0);
  const gain = Math.sqrt(power(dry) / power(wet));
  const both = new Float32Array(2 * dry.length + rate);
  both.set(dry);
  both.set(
    wet.map((x) => x * gain),
    dry.length + rate,
  );
  const peak = both.reduce((a, b) => Math.max(a, Math.abs(b)), 0);
  if (!Number.isFinite(peak) || !peak) throw Error("Invalid audio");
  writeFileSync(
    join(dir, name + ".wav"),
    wav(both.map((x) => (x * 0.88) / peak)),
    { flag: "wx" },
  );
  console.log(name, "second take at", (1 + dry.length / rate).toFixed(3), "s");
}

if (dir && option === "--context") {
  const { renderVoice, renderWithProfile } = await import("../voice.mjs");
  const { speech } = await import("../speech.mjs");
  const { default: previous } = await import("./initial-profile.mjs");
  const song = parseScore(songs["Can you hear me sing?"]);
  pair("lyrics-ab", render(song), renderVoice(song, {}, true));
  const { line } = speech(
    "The orange umbrella is mine. Which movie did they watch?",
  );
  pair("speech-ab", renderWithProfile(line, {}, previous), renderVoice(line));
} else if (dir && option === "--song") {
  const { renderVoice } = await import("../voice.mjs");
  const lyrics = parseScore(songs["Can you hear me sing?"]);
  // Match the first five syllables and final hold in song.mjs compare().
  const offsets = [0, 4, 2, 7, 5, 3];
  for (const [name, base, duration] of [
    ["song-low", 53, 0.27],
    ["song-high", 65, 0.56],
  ]) {
    const song = lyrics.map(([, , ipa], i) => [
      base + offsets[i],
      ipa === "-" ? duration * 0.7 : duration,
      ipa,
    ]);
    pair(name, renderVoice(song, {}, true), renderVoice(song, {}, "sung"));
  }
} else if (dir && !option) {
  const model = JSON.parse(readFileSync(join(dir, "envelope.json")));
  const line = parseScore(songs["Held-out lyrics"]);
  pair(
    "compare",
    render(line, { articulation: 0 }),
    render(line, { envelope: model, articulation: 0 }),
  );
} else
  throw Error("Expected an output directory and optional --context or --song");
