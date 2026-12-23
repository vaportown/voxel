import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { candidates, sourceVoice, renderVoice } from "../voice.mjs";
import { speech } from "../speech.mjs";
import { challenge, confirm, generalization } from "./challenge.mjs";

const [work, shard, mode] = process.argv.slice(2);
if (
  !["0", "1", "2", "3"].includes(shard) ||
  !(mode === "validate" || candidates.includes(mode))
)
  throw Error("Expected a worker number and a speech evaluation mode.");
const read = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const validating = mode === "validate";
const rows = validating
  ? [...challenge().slice(0, 12), ...read("unseen"), ...read("novel")]
  : [...challenge().slice(12), ...confirm(), ...generalization()];
if (shard === "0")
  writeFileSync(
    join(work, validating ? "validation.json" : "render96.json"),
    JSON.stringify(rows.map((r) => r.text)),
  );
for (let i = Number(shard); i < rows.length; i += 4) {
  const { line, guesses } = speech(rows[i].text);
  if (guesses.length) throw Error("Unexpected pronunciation fallback.");
  const control = renderVoice(line, {}, "contacts");
  function save(name, pcm) {
    if (
      pcm.length !== control.length ||
      !pcm.some(Boolean) ||
      !pcm.every((x) => Number.isFinite(x) && Math.abs(x) <= 1)
    )
      throw Error("Invalid or unmatched speech.");
    const file =
      (validating ? "validation-" : "take-") + i + "-" + name + ".f32";
    writeFileSync(join(work, file), pcm);
  }
  // Use benchmark96.py's two existing Voxel slots. quality96.py restores
  // the actual names in the report, including in mismatch transcripts.
  save("baseline", control);
  for (const candidate of validating ? candidates : [mode]) {
    const stream = sourceVoice(line, {}, candidate);
    const pcm = new Float32Array(stream.frames);
    stream.read(pcm);
    save(validating ? candidate : "contacts", pcm);
  }
}
