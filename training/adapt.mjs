// Keep the new words separate from both acoustic validation and ASR scoring.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseDictionary } from "../english.mjs";
import { drills } from "./drills.mjs";
import { prepare } from "./phones.mjs";
import initial from "../contacts-profile.mjs";
import { speech } from "../speech.mjs";
import { renderVoice, renderWithProfile } from "../voice.mjs";
import { challenge, confirm, generalization } from "./challenge.mjs";

const [dir, stage, previous] = process.argv.slice(2);
const load = (name) => JSON.parse(readFileSync(join(dir, name + ".json")));
const source = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const save = (name, data) =>
  writeFileSync(join(dir, name + ".json"), JSON.stringify(data));
const dictionary = parseDictionary(
  readFileSync(join(dir, "cmudict.dict"), "utf8"),
);

if (stage === "prepare") {
  const plan = load("plan");
  // The first run trained on 1–75 and reserved 76–100 for validation.
  const start = previous ? 100 : 0;
  const count = previous ? 300 : 75;
  const held = previous ? 50 : 25;
  const end = start + count + held;
  const train = drills(plan.slice(start), dictionary, count);
  const tests = drills(plan.slice(start + count), dictionary, held);
  const ordinary = [...source("unseen"), ...source("novel")];
  const rows = [...train, ...tests, ...ordinary];
  if (
    new Set(plan.slice(0, end)).size !== end ||
    ordinary.length !== 32 ||
    new Set(rows.map((r) => r.text)).size !== rows.length
  )
    throw Error("Expected disjoint teacher drills and probes.");
  save(
    "manifest",
    rows.map(({ text, lexicon }, i) =>
      prepare({ text, lexicon, split: i < train.length ? "train" : "probe" }),
    ),
  );
  save("initial", initial);
  save("drill-count", tests.length);
  if (previous)
    save("batch", {
      train: plan.slice(start, start + count),
      probe: plan.slice(start + count, end),
    });
} else if (stage === "render") {
  const profile = load("adapted");
  const reference = previous
    ? JSON.parse(readFileSync(join(previous, "adapted.json")))
    : null;
  const probe = source("coda-lines").filter((r) => r.split === "probe");
  const benchmark = [
    ...challenge().slice(12),
    ...confirm(),
    ...generalization(),
  ];
  for (const [split, rows] of Object.entries({ probe, benchmark })) {
    const output = [];
    for (const [i, { text, target }] of rows.entries()) {
      const { line, guesses } = speech(text, target ? { dictionary } : {});
      if (guesses.length) throw Error("Missing pronunciation.");
      const source = reference
        ? renderWithProfile(line, {}, reference, "projection")
        : renderVoice(line, {}, "source");
      const candidate = renderWithProfile(line, {}, profile, "projection");
      if (source.length !== candidate.length) throw Error("Timing changed.");
      const files = [source, candidate].map((pcm, j) => {
        if (!pcm.some(Boolean) || !pcm.every((x) => Math.abs(x) <= 1))
          throw Error("Invalid adaptation audio.");
        const file = split + "-" + i + "-" + j + ".f32";
        writeFileSync(join(dir, file), pcm);
        return file;
      });
      output.push({ text, target, files });
    }
    save(split, output);
  }
} else throw Error("Choose prepare or render.");
