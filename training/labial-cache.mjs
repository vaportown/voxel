// Reconstruct the training side of the connected-phrase cache from run 51241943559.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { endianness } from "node:os";
import { join } from "node:path";
import { frames, transitionDimensions } from "../contour.mjs";
import { parseDictionary } from "../english.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { rate } from "../tract.mjs";
import { coverage } from "./coverage.mjs";
import { drills } from "./drills.mjs";
import { phraseRows } from "./phrases.mjs";

const digest = data => createHash("sha256").update(data).digest("hex");
const width = transitionDimensions + 40 + 3;
const load = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));

function pinned(work, name, expected) {
  const bytes = readFileSync(join(work, name));
  if (digest(bytes) !== expected) throw Error("Unexpected training input " + name);
  return bytes;
}

export function trainingRows(work) {
  const keys = JSON.parse(pinned(work, "cache/plan.json",
    "f022f4a460014771e896393bcd002de26b181188453ee46e1a00e7b7b5ad0b43"));
  const dictionary = parseDictionary(pinned(work, "cmudict.dict",
    "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22").toString("utf8"));
  // Match contacts.mjs, then the two separate batches of adapt.mjs.
  // Starting the second batch at 100 skips the pilot's reserved words.
  const rows = [
    ...load("conversation").filter(row => row.split === "train"),
    ...load("extended"),
    ...coverage(),
    ...drills(keys, dictionary, 75),
    ...drills(keys.slice(100), dictionary, 300),
  ];
  for (const { text } of phraseRows(load("phrases"), "train")) {
    const words = new Set(text.slice(0, -1).toLowerCase().split(" "));
    rows.push({ text, lexicon: Array.from(words, w => [w, dictionary.get(w)]) });
  }
  // The binary cache stores sentence IDs. Pin the corresponding text order too.
  if (rows.length !== 775 || digest(JSON.stringify(rows.map(r => r.text))) !==
      "7877a12092845a61839d848109eb9ebc0e92c892546e66ae447f8f92291768ac")
    throw Error("Mismatched acoustic training texts");
  return rows;
}

function kind(phones, j, t) {
  const p = phones[j], left = phones[j - 1], right = phones[j + 1];
  if (p.burst) return 4;
  if ("pbtdkɡ".includes(p.symbol)) return 3;
  if (!(p.symbol in vowel)) return 2;
  return (left?.linked && !(left.symbol in vowel) && t - p.start < .03) ||
    (p.linked && !(right.symbol in vowel) && p.end - t < .03) ? 1 : 0;
}

export function* alignedRows(rows, data) {
  if (!(data instanceof Float32Array) || data.length % width)
    throw Error("Expected complete acoustic frames");
  let offset = 0;
  for (const [i, row] of rows.entries()) {
    const dictionary = row.lexicon ? new Map(row.lexicon) : null;
    const { line, guesses } = speech(row.text, { delivery: "classic", dictionary });
    if (guesses.length) throw Error("Unknown training pronunciation in sentence " + i);
    const score = plan(line);
    const count = Math.ceil(Math.round(score.seconds * rate) / 240);
    const inputs = [], targets = [];
    let j = 0;
    for (const input of frames(line, count, score.lead, score, 4)) {
      const t = inputs.length * .01;
      if (!input) {
        inputs.push(null);
        targets.push(null);
        continue;
      }
      while (score.phones[j].end <= t) j++;
      // contacts.mjs appends the kind, zero-based sentence ID, and
      // one-based frame number. Inactive positions have no cache record.
      const end = offset + width;
      if (end > data.length || data[end - 3] !== kind(score.phones, j, t) ||
          data[end - 2] !== i || data[end - 1] !== inputs.length + 1 ||
          !input.every((x, k) => x === data[offset + k]))
        throw Error(`Mismatched acoustic features at sentence ${i}, frame ${inputs.length + 1}`);
      const bands = data.subarray(offset + transitionDimensions, end - 3);
      if (!bands.every(Number.isFinite)) throw Error("Nonfinite teacher spectrum");
      // Both views share one backing buffer even if a caller retains every sentence.
      inputs.push(data.subarray(offset, offset + transitionDimensions));
      targets.push(bands);
      offset = end;
    }
    yield { score, inputs, targets };
  }
  if (offset !== data.length) throw Error("Unexpected trailing acoustic frames");
}

export function* cachedRows(work) {
  const rows = trainingRows(work);
  const bytes = pinned(work, "cache/train.f32",
    "f219780760b4164ed62fc3914b1b86ec541df4eb0260f20e7b6618f168efb0ef");
  if (endianness() !== "LE" || width !== 419 || bytes.length !== 121727 * width * 4)
    throw Error("Expected 121727 little-endian training frames");
  yield* alignedRows(rows, new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4));
}
