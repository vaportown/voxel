import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { consonant, diphthongs, syllabics, syllable, vowel } from "../plan.mjs";
import { parseScore } from "../score.mjs";
import { speech } from "../speech.mjs";
import { renderVoice } from "../voice.mjs";
import { coverage as supplement } from "./coverage.mjs";
import { prepare } from "./phones.mjs";

const consonants = [...consonant, "tʃ", "dʒ"];
const nuclei = [...Object.keys(vowel), ...diphthongs];
export const inventory = {
  nucleus: [
    ...nuclei,
    ...syllabics,
    ...nuclei.map((s) => s[0] + "\u0303" + s.slice(1)),
  ],
  onset: consonants,
  coda: consonants,
};

const read = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));

function counts(rows) {
  const data = { sentences: rows.length, syllables: 0 };
  for (const [part, symbols] of Object.entries(inventory))
    data[part] = Object.fromEntries(symbols.map((symbol) => [symbol, 0]));
  for (const row of rows) {
    for (const { ipa } of prepare(row).tokens) {
      const parts = syllable(ipa);
      data.syllables++;
      const key = parts.nasal
        ? parts.nucleus[0] + "\u0303" + parts.nucleus.slice(1)
        : parts.nucleus;
      data.nucleus[key]++;
      // The planner realizes each affricate in two steps. Count it once
      // inside a syllable margin, never across a syllable boundary.
      for (const part of ["onset", "coda"]) {
        const sounds = parts[part].join("").match(/tʃ|dʒ|./gu) ?? [];
        for (const symbol of sounds) data[part][symbol]++;
      }
    }
  }
  return data;
}

export function coverage() {
  const conversation = read("conversation").filter((r) => r.split === "train");
  const training = [...conversation, ...read("extended")];
  return {
    training: counts(training),
    contacts: counts([...training, ...supplement()]),
    practice: counts(read("practice")),
  };
}

// Fix the duration so different word timing alone cannot pass the check.
function probe(ipa, part, sung) {
  if (sung) return parseScore("@240 G3:.5 /" + ipa + "/");
  const { line } = speech("/" + ipa + "/.");
  line[0][1] = 0.125;
  line[0][3].onset = part === "onset" ? 0.06 : 0;
  line[0][3].coda = part === "coda" ? 0.06 : 0;
  return line;
}

function distinct(a, b) {
  if (a.length !== b.length) throw Error("Unequal probe lengths");
  for (let i = a.length - 1; i >= 0; i--)
    if (Math.abs(a[i] - b[i]) > 0.0001) return true;
  return false;
}

export function auditSignals() {
  let renders = 0;
  for (const [part, symbols] of Object.entries(inventory)) {
    for (const sung of [false, true]) {
      const prior = new Map();
      for (const symbol of symbols) {
        const ipa =
          part === "onset"
            ? symbol + "ɑ"
            : part === "coda"
              ? "ɑ" + symbol
              : symbol;
        const line = probe(ipa, part, sung);
        const pair = [];
        for (const [i, filtered] of (sung
          ? [false, true, "sung"]
          : [false, true]
        ).entries()) {
          const label = [
            sung ? "song" : "speech",
            filtered === "sung"
              ? "sung model"
              : filtered
                ? "speech model"
                : "raw",
            ipa,
          ].join(" ");
          const pcm = renderVoice(line, {}, filtered);
          if (
            !pcm.every(Number.isFinite) ||
            !pcm.some((x) => Math.abs(x) > 0.001)
          )
            throw Error("Invalid or quiet signal for " + label);
          for (const [other, samples] of prior)
            if (!distinct(pcm, samples[i]))
              throw Error("Duplicate signal for " + label + " and " + other);
          pair.push(pcm);
          renders++;
        }
        for (let j = 1; j < pair.length; j++)
          if (!distinct(pair[j - 1], pair[j]))
            throw Error("Filter had no effect on " + ipa);
        prior.set(ipa, pair);
      }
    }
  }
  return renders;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const { training, contacts, practice } = coverage();
  for (const [name, data] of Object.entries({ training, contacts, practice }))
    console.log(
      name,
      data.sentences,
      "sentences,",
      data.syllables,
      "syllables",
    );
  for (const [part, symbols] of Object.entries(inventory)) {
    console.log(
      part,
      symbols.length,
      "symbols. Counts show Classic/Contacts/practice.",
    );
    console.log(
      symbols
        .map(
          (s) =>
            s +
            " " +
            training[part][s] +
            "/" +
            contacts[part][s] +
            "/" +
            practice[part][s],
        )
        .join("  "),
    );
  }
  if (process.argv.includes("--render"))
    console.log(
      auditSignals(),
      "renders passed. Signal differences do not measure listener recognition.",
    );
}
