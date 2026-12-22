import original from "../profile.mjs";
// Exercise the shipping articulation planner and renderer, including its
// timing clamps. Corpus IPA is supplied directly to isolate acoustic error.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { phrase, timingFeatures } from "../prosody.mjs";
import { Singer } from "../singer.mjs";
import { features } from "../envelope.mjs";
import { vowel } from "../plan.mjs";
const [dir, pass] = process.argv.slice(2);
const corpus = JSON.parse(
  readFileSync(new URL("corpus.json", import.meta.url)),
);
const read = (name) => JSON.parse(readFileSync(join(dir, name + ".json")));
const save = (data) =>
  writeFileSync(join(dir, "utterances.json"), JSON.stringify(data));
if (pass === "features") {
  save(
    corpus.map(({ words }) =>
      words.map(({ ipa }, i) => timingFeatures(ipa, i, words.length)),
    ),
  );
} else {
  const timing = read("durations");
  const rows = [];
  for (const [index, row] of corpus.entries()) {
    if (pass !== "dry" && row.split !== "test") continue;
    const tokens = row.words.map((w) => ({
      ...w,
      stress: w.phones.includes("ˈ") ? 1 : 0,
    }));
    const line = phrase(
      tokens,
      ".",
      { speed: 1, pitch: 175, expression: 1 },
      timing,
    );
    const singer = new Singer(line, {
      articulation: 0,
      detail: pass === "dry" ? 0 : 1,
      envelope: pass === "speech" ? read("speech") : original,
    });
    const audio = new Float32Array(singer.frames);
    singer.read(audio);
    if (!audio.every(Number.isFinite)) throw Error("Nonfinite output");
    const spans = singer.score.notes.map((n) => {
      const parts = singer.score.phones.filter(
        (p) => p.group === n.group && p.symbol in vowel,
      );
      return [
        parts[0].start,
        parts.at(-1).end,
        features(n.group, n.pitch),
        n.end - n.start,
      ];
    });
    const file = index + "-speech.f32";
    writeFileSync(join(dir, file), audio);
    rows.push({ index, file, spans });
  }
  save(rows);
}
