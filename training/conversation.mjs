// Generate the phoneme string and index its components before asking Kokoro
// for durations. Syllables inside a word have no separating space.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tokenize } from "../english.mjs";
import { phrase, rhythmFeatures } from "../prosody.mjs";
import { syllable, plan } from "../plan.mjs";
import { render } from "../singer.mjs";
import original from "../timing.mjs";

const [dir, pass] = process.argv.slice(2);
const corpus = JSON.parse(
  readFileSync(new URL("conversation.json", import.meta.url)),
);
const vowels = {
  aɪ: "I",
  aʊ: "W",
  eɪ: "A",
  oʊ: "Q",
  ɔɪ: "Y",
  ɑ: "ɑː",
  ɔ: "ɔː",
  i: "iː",
  u: "uː",
  ɝ: "ɜː",
  ɚ: "ə",
  æ: "a",
};
const consonants = (phones) =>
  phones.join("").replaceAll("tʃ", "ʧ").replaceAll("dʒ", "ʤ");
function prepare({ text, split }) {
  const tokens = tokenize(text);
  const mark = tokens.pop()?.pause;
  if (!mark || !tokens.length || tokens.some((t) => t.guessed || t.pause))
    throw Error("Expected one dictionary-covered sentence per row");
  let input = "";
  const segments = tokens.map((t, i) => {
    const { onset, nucleus, coda } = syllable(t.ipa);
    const stress = t.stress === 1 ? "ˈ" : t.stress === 2 ? "ˌ" : "";
    const group = [
      consonants(onset),
      stress + (vowels[nucleus] ?? nucleus),
      consonants(coda),
    ];
    if (i && !t.continuation) input += " ";
    const start = input.length;
    const edges = [start];
    for (const part of group) {
      input += part;
      edges.push(input.length);
    }
    return { edges, features: rhythmFeatures(tokens, i) };
  });
  return { text, split, input: input + mark, segments, tokens, mark };
}
const rows = corpus.map(prepare);
if (pass === "prepare") {
  writeFileSync(join(dir, "sentences.json"), JSON.stringify(rows));
} else if (pass === "measure") {
  const model = JSON.parse(readFileSync(join(dir, "rhythm.json")));
  const results = [];
  for (const [index, { tokens, mark, split }] of rows.entries()) {
    if (split !== "test") continue;
    const entry = { index };
    for (const [name, rhythm, articulation] of [
      ["original", 0, 0],
      ["articulation", 0, 1],
      ["rhythm", 1, 0],
      ["contextual", 1, 1],
    ]) {
      const line = phrase(
        tokens,
        mark,
        { pitch: 175, speed: 1, expression: 1, rhythm },
        original,
        model,
      );
      plan(line);
      entry[name] = line.map(([, d, , { onset, coda }]) => [
        onset,
        d - onset - coda,
        coda,
      ]);
      const pcm = render(line, { articulation, detail: 1 });
      if (!pcm.every(Number.isFinite)) throw Error("Nonfinite waveform");
      writeFileSync(join(dir, index + "-" + name + ".f32"), pcm);
    }
    results.push(entry);
  }
  writeFileSync(join(dir, "evaluation.json"), JSON.stringify(results));
} else throw Error("Choose prepare or measure");
