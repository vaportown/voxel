import {
  readFileSync,
  writeFileSync,
  openSync,
  closeSync,
  writeSync,
} from "node:fs";
import { join } from "node:path";
import { alignment, targets } from "./align-contacts.mjs";
import { coverage } from "./coverage.mjs";
import { challenge, confirm, generalization } from "./challenge.mjs";
import { prepare } from "./phones.mjs";
import { plan, vowel } from "../plan.mjs";
import { speech } from "../speech.mjs";
import {
  frames,
  contextDimensions,
  transitionDimensions,
} from "../contour.mjs";
import { analyze } from "../trajectory.mjs";
import { renderWithProfile, renderVoice } from "../voice.mjs";
import classic from "../contour-profile.mjs";

const [dir, stage, part] = process.argv.slice(2);
const file = (name) => join(dir, name);
const load = (name) => JSON.parse(readFileSync(file(name + ".json")));
const save = (name, data) =>
  writeFileSync(file(name + ".json"), JSON.stringify(data));
const source = (name) =>
  JSON.parse(readFileSync(new URL(name + ".json", import.meta.url)));
const test = [...challenge().slice(12), ...confirm(), ...generalization()];

function prepareRows() {
  const base = [
    ...source("conversation").filter((r) => r.split === "train"),
    ...source("extended"),
  ];
  const supplement = coverage();
  const holdout = [...source("unseen"), ...source("novel")];
  const rows = [
    ...[...base, ...supplement].map((r) => prepare({ ...r, split: "train" })),
    ...holdout.map((r) => prepare({ ...r, split: "probe" })),
  ];
  const all = [...rows, ...test];
  if (
    base.length !== 240 ||
    holdout.length !== 32 ||
    new Set(all.map((r) => r.text.toLowerCase().slice(0, -1))).size !==
      all.length
  )
    throw Error(
      "Expected disjoint training, acoustic probe, and benchmark sentences",
    );
  save("manifest", rows);
  save("initial", classic);
  save(
    "render96",
    test.map((r) => r.text),
  );
  console.log(
    "Train",
    base.length,
    "+",
    supplement.length,
    "Probe",
    holdout.length,
    "Benchmark",
    test.length,
  );
}

// The final columns identify frame groups for the acoustic report. They
// are never model inputs. Keep training and probe files separate.
function features() {
  const batch = part === "drills";
  if (!batch && !["0", "1"].includes(part)) throw Error("Expected acoustic shard 0 or 1");
  const suffix = batch ? "" : "-" + part;
  const n = transitionDimensions;
  const files = {
    train: openSync(file("train" + suffix + ".f32"), "w"),
    probe: openSync(file("probe" + suffix + ".f32"), "w"),
  };
  const stats = {
    train: { rows: 0, syllables: 0, frames: 0 },
    probe: { rows: 0, syllables: 0, frames: 0 },
  };
  try {
    for (const [i, row] of load("manifest").entries()) {
      if (!batch && (i < 240 ? "0" : "1") !== part) continue;
      const set = stats[row.split];
      const bytes = readFileSync(file(i + "-teacher.f32"));
      const spectrum = analyze(
        new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4),
      );
      const dictionary = row.lexicon ? new Map(row.lexicon) : null;
      const { line } = speech(row.text, { delivery: "classic", dictionary });
      const score = plan(line);
      const knots = alignment(
        score,
        row,
        load(i + "-alignment"),
        load(i + "-edges"),
        spectrum,
      );
      const at = targets(knots, spectrum);
      const count = Math.ceil(Math.round(score.seconds * 24000) / 240);
      const width = n + 40 + 3;
      const data = new Float32Array(count * width);
      let frame = 0,
        p = 0,
        k = 0;
      set.rows++;
      set.syllables += line.length;
      for (const x of frames(line, count, score.lead, score, 4)) {
        const t = frame++ * 0.01;
        if (x === null) continue;
        while (score.phones[p].end <= t) p++;
        const cur = score.phones[p],
          prev = score.phones[p - 1],
          next = score.phones[p + 1];
        const consonant = !(cur.symbol in vowel);
        const edge =
          !consonant &&
          ((prev?.linked && !(prev.symbol in vowel) && t - cur.start < 0.03) ||
            (cur.linked && !(next.symbol in vowel) && cur.end - t < 0.03));
        const stop = "pbtdkɡ".includes(cur.symbol);
        const kind = cur.burst ? 4 : stop ? 3 : consonant ? 2 : edge ? 1 : 0;
        data.set(x, k);
        data.set(at(t), k + n);
        data.set([kind, i, frame], k + n + 40);
        k += width;
        set.frames++;
      }
      const active = data.subarray(0, k);
      if (
        !active.length ||
        !active.every(Number.isFinite) ||
        writeSync(files[row.split], active) !== active.byteLength
      )
        throw Error("Invalid training data");
    }
  } finally {
    for (const fd of Object.values(files)) closeSync(fd);
  }
  save("dimensions" + suffix, {
    inputs: n,
    prefix: contextDimensions,
    outputs: 40,
    ...stats,
  });
}

function render() {
  const offline = stage === "listen";
  const net = offline ? null : load("contacts");
  if (!offline && (net.version !== 4 || !["0", "1", "2", "3"].includes(part)))
    throw Error("Expected a transition model and shard");
  if (offline)
    save(
      "render96",
      test.map((r) => r.text),
    );
  for (
    let i = offline ? 1 : Number(part);
    i < test.length;
    i += offline ? 12 : 4
  ) {
    const { line, guesses } = speech(test[i].text, { delivery: "classic" });
    if (guesses.length) throw Error("Unexpected pronunciation fallback");
    let length;
    for (const [name, profile] of [
      ["baseline", classic],
      ["contacts", net],
    ]) {
      const pcm = offline
        ? renderVoice(line, {}, name === "contacts" ? "contacts" : true)
        : renderWithProfile(line, {}, profile);
      if (
        !pcm.some(Boolean) ||
        !pcm.every((x) => Number.isFinite(x) && Math.abs(x) <= 1) ||
        (length && pcm.length !== length)
      )
        throw Error("Invalid or unmatched takes");
      length = pcm.length;
      writeFileSync(file("take-" + i + "-" + name + ".f32"), pcm);
    }
  }
}

if (stage === "prepare") prepareRows();
else if (stage === "features") features();
else if (stage === "render" || stage === "listen") render();
else throw Error("Expected prepare, features, render, or listen");
