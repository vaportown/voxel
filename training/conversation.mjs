import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { prepare } from "./phones.mjs";
import { phrase } from "../prosody.mjs";
import { plan } from "../plan.mjs";
import { render } from "../singer.mjs";
import original from "../timing.mjs";

const [dir, pass] = process.argv.slice(2);
const corpus = JSON.parse(
  readFileSync(new URL("conversation.json", import.meta.url)),
);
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
