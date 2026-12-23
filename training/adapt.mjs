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

const [dir, stage] = process.argv.slice(2);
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
  const train = drills(plan, dictionary, 75);
  const tests = drills(plan.slice(75), dictionary, 25);
  const ordinary = [...source("unseen"), ...source("novel")];
  const rows = [...train, ...tests, ...ordinary];
  if (
    new Set(plan.slice(0, 100)).size !== 100 ||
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
} else if (stage === "render") {
  const profile = load("adapted");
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
      const source = renderVoice(line, {}, "source");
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
