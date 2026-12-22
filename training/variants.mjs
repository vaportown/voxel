// Compare final consonant durations without changing the installed model.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { endianness } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { tokenize } from "../english.mjs";
import { syllable } from "../plan.mjs";
import { phrase } from "../prosody.mjs";
import model from "../rhythm.mjs";
import { render, rate } from "../singer.mjs";
import original from "../timing.mjs";

export function variant(name, source = model) {
  const weights = structuredClone(source);
  switch (name) {
    case "current":
      break;
    case "noTail":
      weights.last[2] = 0;
      break;
    case "halfTail":
      weights.last[2] *= 0.5;
      weights.lastStress[2] *= 0.5;
      break;
    case "projected":
      weights.last[2] = 0.024;
      weights.lastStress[2] = 0;
      break;
    default:
      throw Error("Unknown rhythm variant " + name);
  }
  return weights;
}

function compare(dir) {
  if (!dir || rate !== 24000)
    throw Error("Use node training/variants.mjs OUT at 24 kHz");
  const corpus = JSON.parse(
    readFileSync(new URL("conversation.json", import.meta.url)),
  );
  mkdirSync(dir, { recursive: true });
  const results = [];
  const firm = { breath: 0.12, effort: 0.75 };
  for (const [name, edit, pitch, voice] of [
    ["current", "current", 175, {}],
    ["noTail", "noTail", 175, {}],
    ["halfTail", "halfTail", 175, {}],
    ["projected", "projected", 175, {}],
    ["firm", "current", 175, firm],
    ["lower", "current", 145, {}],
    ["combined", "projected", 145, firm],
  ]) {
    const weights = variant(edit);
    const rows = [];
    let clipped = 0,
      codas = 0;
    for (const [index, { text, split }] of corpus.entries()) {
      const tokens = tokenize(text);
      const mark = tokens.pop()?.pause;
      if (!mark || !tokens.length || tokens.some((t) => t.guessed || t.pause))
        throw Error("Expected one dictionary-covered sentence per row");
      const line = phrase(
        tokens,
        mark,
        { pitch, speed: 1, expression: 1, rhythm: 1 },
        original,
        weights,
      );
      if (split === "train") {
        const right = syllable(tokens.at(-1).ipa).coda.length;
        if (right) {
          codas++;
          if (line.at(-1)[3].coda >= 0.122 * right - 1e-9) clipped++;
        }
        if (index > 60 || index % 4 !== 0) continue;
      }
      const pcm = render(line, { articulation: 1, detail: 1, ...voice });
      if (!pcm.every(Number.isFinite)) throw Error("Nonfinite waveform");
      const file = index + "-variant-" + name + ".f32";
      const bytes = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength);
      if (endianness() === "BE") bytes.swap32();
      writeFileSync(join(dir, file), bytes);
      rows.push({ index, text, split, file });
    }
    results.push({ name, clipped, codas, rows });
  }
  writeFileSync(join(dir, "variants.json"), JSON.stringify(results));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  compare(process.argv[2]);
