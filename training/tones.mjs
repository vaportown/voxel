// Sing the measured mean pitch of a sustained vowel. Short analysis
// windows exclude the synthetic entry and release.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { render } from "../singer.mjs";
import { features } from "../envelope.mjs";
import { syllable } from "../plan.mjs";
const [dir, pass] = process.argv.slice(2);
const read = (name) => JSON.parse(readFileSync(join(dir, name + ".json")));
const envelope = ["fixed", "singing"].includes(pass) ? read(pass) : null;
const labels = [];
for (const [index, { ipa, pitch, split }] of read("tones").entries()) {
  if (pass !== "dry" && split !== "test") continue;
  const pcm = render([[pitch, 0.85, ipa]], {
    seed: 1,
    vibrato: 0,
    envelope,
    detail: pass === "dry" ? 0 : 1,
  });
  if (!pcm.every(Number.isFinite)) throw Error("Bad tone");
  const file = index + "-tone.f32";
  writeFileSync(join(dir, file), pcm);
  labels.push({ file, index, features: features(syllable(ipa), pitch) });
}
writeFileSync(join(dir, "measurements.json"), JSON.stringify(labels));
