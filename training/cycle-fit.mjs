import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { frames } from "../contour.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { analyze } from "../trajectory.mjs";
import { rate } from "../tract.mjs";
import { alignment } from "./align-contacts.mjs";
import { periodicFeatures } from "./cycle-features.mjs";
import { prepare } from "./phones.mjs";

export function trainingRows() {
  const corpus = JSON.parse(readFileSync(new URL("conversation.json", import.meta.url)));
  const rows = corpus.filter(r => r.split === "train");
  if (rows.length !== 64 || new Set(rows.map(r => r.text)).size !== 64)
    throw Error("Expected 64 distinct training sentences");
  return rows.map(prepare);
}

// Interpolate teacher time on the same knots used for contact training.
// Keep the original frame indices through rests and discard inactive rows.
export function mapping(row, spans, edges, teacher) {
  const { line, guesses } = speech(row.text);
  if (guesses.length || line.length !== row.tokens.length ||
      line.some((n, j) => n[2] !== row.tokens[j].ipa))
    throw Error("Mismatched teacher and speech phones");
  const score = plan(line);
  const knots = alignment(score, row, spans, edges, analyze(teacher));
  const count = Math.ceil(Math.round(score.seconds * rate) / 240);
  const records = [];
  let j = 0, frame = 0;
  for (const input of frames(line, count, score.lead, score, 4)) {
    const t = frame++ * .01;
    if (!input) continue;
    while (j + 2 < knots.length && knots[j + 1][0] <= t) j++;
    const [left, a] = knots[j], [right, b] = knots[j + 1];
    const time = a + (b - a) * (t - left) / (right - left);
    if (t < left || t >= right || !(time >= 0 && time * rate < teacher.length))
      throw Error("Active frame outside the teacher alignment");
    records.push([time, periodicFeatures(input)]);
  }
  if (!records.length) throw Error("Missing active speech frames");
  return records;
}

function main(work, stage) {
  const rows = trainingRows();
  const load = name => JSON.parse(readFileSync(join(work, name + ".json")));
  const save = (name, data) => writeFileSync(join(work, name + ".json"), JSON.stringify(data));
  if (stage === "prepare") return save("manifest", rows);
  if (stage !== "map") throw Error("Expected prepare or map");
  if (JSON.stringify(load("manifest")) !== JSON.stringify(rows))
    throw Error("Unexpected periodicity training manifest");
  for (const [i, row] of rows.entries()) {
    const bytes = readFileSync(join(work, i + "-teacher.f32"));
    if (!bytes.length || bytes.length % 4) throw Error("Invalid teacher waveform length");
    const pcm = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    save(i + "-mapping", mapping(row, load(i + "-alignment"), load(i + "-edges"), pcm));
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  main(...process.argv.slice(2));
