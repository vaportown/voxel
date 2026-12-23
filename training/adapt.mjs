// Keep the new words separate from both acoustic validation and ASR scoring.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseDictionary } from "../english.mjs";
import { drills } from "./drills.mjs";
import { prepare } from "./phones.mjs";
import { phraseRows, preparePhrases } from "./phrases.mjs";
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

if (stage === "phrases") {
  const groups = source("phrases");
  const reserved = [
    ...challenge(), ...confirm(), ...generalization(),
    ...source("coda-lines").filter((r) => r.split === "probe"),
    ...source("heldout").map((text) => ({ text })),
    ...source("unseen"), ...source("novel"),
    ...source("conversation"), ...source("extended"),
  ];
  save("manifest", preparePhrases(groups, dictionary, load("plan"), reserved));
  save("initial", initial);
  save("batch", groups);
} else if (stage === "prepare") {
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
} else if (["render", "heldout", "connected"].includes(stage)) {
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
  let sets = { probe, benchmark };
  if (stage !== "render") {
    const keys = load("plan").slice(400, 450);
    const prompts = source("heldout");
    if (!reference || keys.length !== 50 || prompts.length !== 50 || new Set(prompts).size !== 50)
      throw Error("Expected the saved pilot and 50 fresh sentences.");
    sets = {
      heldout: prompts.map((text, i) => {
        const word = keys[i].replace(/\(\d+\)$/, "");
        const words = text.slice(0, -1).toLowerCase().split(" ");
        if (!dictionary.has(keys[i]) || words.filter((w) => w === word).length !== 1)
          throw Error("The prompt must contain the reserved word once.");
        // Preserve the numbered variant in the audio, never in the reference text.
        words[words.indexOf(word)] = keys[i];
        return { text: text.replaceAll("-", " "), input: words.join(" ") + text.at(-1) };
      }),
    };
  }
  if (stage === "connected") {
    sets.probe = probe;
    sets.benchmark = benchmark;
    sets.phrases = phraseRows(source("phrases"), "probe");
  }
  for (const [split, rows] of Object.entries(sets)) {
    const output = [];
    for (const [i, { text, target, input }] of rows.entries()) {
      const { line, guesses } = speech(input ?? text, target || input ? { dictionary } : {});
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
} else throw Error("Unknown adaptation stage.");
