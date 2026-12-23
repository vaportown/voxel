// Training and inference use the same note grid and timed IPA. The teacher
// supplies levels only. Never give its audio, durations, or text to the model.
import {
  readFileSync,
  writeFileSync,
  openSync,
  writeSync,
  closeSync,
} from "node:fs";
import { join } from "node:path";
import { prepare } from "./phones.mjs";
import { speech } from "../speech.mjs";
import { plan, vowel } from "../plan.mjs";
import { rate } from "../singer.mjs";
import { analyze } from "../trajectory.mjs";
import { frames, sungDimensions, predictor } from "../contour.mjs";
import { renderWithProfile } from "../voice.mjs";
import speechProfile from "../contour-profile.mjs";

const [dir, stage] = process.argv.slice(2);
const path = (name) => join(dir, name + ".json");
const read = (name) => JSON.parse(readFileSync(path(name)));
const save = (name, x) => writeFileSync(path(name), JSON.stringify(x));
const corpus = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
function audio(file) {
  const b = readFileSync(join(dir, file));
  if (!b.length || b.length % 4) throw Error("Expected mono float PCM");
  return new Float32Array(b.buffer, b.byteOffset, b.length / 4);
}

function scoreFor(row, index, upper) {
  return row.tokens.flatMap(({ ipa }, j) => {
    // Shift every sentence into both registers. Vary note lengths within
    // each melody, and carry one vowel across two pitches on some words.
    const k = (index + j * 3 + upper) % 8;
    const pitch = (upper ? 62 : 48) + [0, 4, 5, 7, 12, 9, 7, 2][k];
    const length = [0.23, 0.32, 0.46, 0.64, 0.82][(index + j + upper * 2) % 5];
    return length >= 0.64 && (index + j) % 3 === 0
      ? [
          [pitch, length * 0.55, ipa],
          [pitch - 2, length * 0.45, "-"],
        ]
      : [[pitch, length, ipa]];
  });
}

function train() {
  const file = openSync(join(dir, "examples.f32"), "w");
  const counts = {
    sentences: 0,
    scores: 0,
    alignedFrames: 0,
    recordings: 0,
    vowelFrames: 0,
  };
  const vector = new Float32Array(sungDimensions + 40);
  function append(x, target) {
    vector.set(x);
    vector.set(target, sungDimensions);
    if (!vector.every(Number.isFinite))
      throw Error("Nonfinite training vector");
    if (writeSync(file, vector) !== vector.byteLength)
      throw Error("Incomplete example");
  }
  try {
    for (const [i, row] of read("manifest").entries()) {
      if (row.split !== "train") throw Error("Unexpected evaluation row");
      counts.sentences++;
      const teacher = analyze(audio(i + "-teacher.f32"));
      const spans = read(i + "-alignment");
      for (const upper of [0, 1]) {
        const line = scoreFor(row, i, upper);
        const score = plan(line);
        const groups = score.notes.filter((n) => !n.hold).map((n) => n.group);
        if (spans.length !== groups.length)
          throw Error("Syllable count mismatch");
        const ends = new Map();
        for (const p of score.phones)
          if (p.symbol in vowel) ends.set(p.group, p.end);
        const count = Math.ceil(Math.round(score.seconds * rate) / 240);
        let syllable = 0,
          j = 0;
        for (const x of frames(line, count, score.lead, score, 3)) {
          const t = j++ * 0.01;
          if (!x) continue;
          while (
            syllable + 1 < groups.length &&
            t >= groups[syllable + 1].begin
          )
            syllable++;
          const g = groups[syllable];
          const end = ends.get(g);
          const [start, a, b, finish] = spans[syllable];
          // Stretch the nucleus independently from the consonants on
          // either side. A hold changes pitch without repeating the attack.
          const lerp = (from, to, left, right) =>
            to <= from
              ? left
              : left + ((right - left) * (t - from)) / (to - from);
          const at =
            t < g.start
              ? lerp(g.begin, g.start, start, a)
              : t < end
                ? lerp(g.start, end, a, b)
                : lerp(end, g.finish, b, finish);
          const target =
            teacher[
              Math.min(teacher.length - 1, Math.max(0, Math.round(at * 100)))
            ];
          if (!target) throw Error("Invalid teacher alignment");
          append(x, target);
          counts.alignedFrames++;
        }
        counts.scores++;
      }
    }
    // Real pitch supervision from held vowels. Crop the same center at
    // three lengths, excluding the artificial attack and release edges.
    for (const { ipa, pitch, singer, file } of read("real")) {
      if (!["f6", "m2", "m11"].includes(singer))
        throw Error("Unexpected singer");
      const levels = analyze(audio(file));
      if (levels.length !== 80) throw Error("Expected an 800 ms vowel");
      for (const count of [20, 42, 74]) {
        const line = [[pitch, count / 100, ipa]];
        let j = 0;
        for (const x of frames(line, count, 0, undefined, 3)) {
          if (j >= 3 && j < count - 3) {
            append(x, levels[j + (80 - count) / 2]);
            counts.vowelFrames++;
          }
          j++;
        }
      }
      counts.recordings++;
    }
  } finally {
    closeSync(file);
  }
  if (!counts.vowelFrames || !counts.alignedFrames)
    throw Error("Missing supervision");
  save("dimensions", {
    inputs: sungDimensions,
    outputs: 40,
    version: 3,
    counts,
  });
  console.log(counts);
}

function compare() {
  const model = read("song");
  predictor(model);
  for (const register of ["low", "high"])
    for (const tempo of ["short", "long"]) {
      const name = register + "-" + tempo;
      const rows = corpus("novel").map(({ text }, i) => {
        const { line, guesses } = speech(text);
        if (guesses.length) throw Error("Expected known pronunciations");
        const song = line.flatMap(([, , ipa], j) => {
          const pitch =
            (register === "low" ? 53 : 65) + [0, 4, 2, 7, 5, 2, 4, 0][j % 8];
          const d = tempo === "short" ? 0.27 : 0.56;
          if (j === line.length - 1)
            return [
              [pitch, d, ipa],
              [pitch - 2, d * 0.7, "-"],
            ];
          return [[pitch, d, ipa]];
        });
        const files = {};
        for (const [key, profile] of Object.entries({
          speech: speechProfile,
          sung: model,
        })) {
          const pcm = renderWithProfile(song, {}, profile);
          if (
            pcm.length !== Math.round(plan(song).seconds * rate) ||
            !pcm.every((x) => Math.abs(x) <= 1) ||
            !pcm.some((x) => Math.abs(x) > 0.01)
          )
            throw Error("Invalid singing output");
          const file = name + "-" + i + "-" + key + ".f32";
          writeFileSync(join(dir, file), pcm);
          files[key] = file;
        }
        return { text, files };
      });
      save(name, rows);
    }
}

if (stage === "prepare") {
  const rows = [
    ...corpus("conversation").filter((r) => r.split === "train"),
    ...corpus("extended"),
    ...corpus("practice"),
  ].map(({ text }) => prepare({ text, split: "train" }));
  const test = new Set(
    corpus("novel").map((r) => r.text.toLowerCase().slice(0, -1)),
  );
  if (rows.some((r) => test.has(r.text.toLowerCase().slice(0, -1))))
    throw Error("Test overlap");
  save("manifest", rows);
  save("initial", speechProfile);
} else if (stage === "features") train();
else if (stage === "bench") compare();
else throw Error("Expected prepare, features, or bench");
