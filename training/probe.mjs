// Save synthetic PCM and the actual control timeline for the Python scorer.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Singer } from "../singer.mjs";
import { features } from "../envelope.mjs";
import { vowel } from "../plan.mjs";

const corpus = JSON.parse(
  readFileSync(new URL("corpus.json", import.meta.url)),
);
const [, , dir, weightFile] = process.argv;
const envelope = weightFile ? JSON.parse(readFileSync(weightFile)) : null;
const rows = [];
for (const [index, row] of corpus.entries()) {
  if (envelope && row.split !== "test") continue;
  for (const pitch of [55, 62, 69]) {
    const line = row.words.map((w) => [pitch, 0.55, w.ipa]);
    const singer = new Singer(line, {
      articulation: 0,
      envelope,
      seed: index + 1,
    });
    const pcm = new Float32Array(singer.frames);
    singer.read(pcm);
    if (!pcm.every(Number.isFinite)) throw Error("Non-finite audio");
    const spans = singer.score.notes.map((note) => {
      const parts = singer.score.phones.filter(
        (p) => p.group === note.group && p.symbol in vowel,
      );
      return [parts[0].start, parts.at(-1).end, features(note.group, pitch)];
    });
    const file = index + "-" + pitch + (envelope ? "-wet" : "") + ".f32";
    writeFileSync(join(dir, file), pcm);
    rows.push({ index, pitch, file, spans });
  }
}
writeFileSync(join(dir, "probes.json"), JSON.stringify(rows));
