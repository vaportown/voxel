// Evaluate both envelopes and both pitch contours on Voxel's phone clock.
// Only the four crossed cells share the warped teacher voicing decisions.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { parseDictionary } from "../english.mjs";
import { frames, predictor } from "../contour.mjs";
import { vowel } from "../plan.mjs";
import { color, excitation } from "../quality.mjs";
import { Singer, rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { analyze } from "../trajectory.mjs";
import { alignment, targets } from "./align-contacts.mjs";
import { shapeSource } from "./lab-source.mjs";
import { contrast, details } from "./phase-detail.mjs";
import { distribute } from "./phase-filter.mjs";
import { carriers, compare, project } from "./phase-oracle.mjs";
import { renderer } from "./phase-render.mjs";
import { predictWide } from "./phase-wide.mjs";
import { prepare } from "./phones.mjs";

const load = (work, name) => JSON.parse(readFileSync(join(work, name + ".json")));

function manifest(work) {
  const dictionary = parseDictionary(readFileSync(join(work, "cmudict.dict"), "utf8"));
  const rows = JSON.parse(readFileSync(new URL("unseen.json", import.meta.url)));
  return rows.map(({ text }) => {
    const lexicon = text.slice(0, -1).toLowerCase().split(" ").map(word => {
      if (!dictionary.has(word)) throw Error("Missing pronunciation for " + word);
      return [word, dictionary.get(word)];
    });
    return prepare({ text, lexicon, split: "probe" });
  });
}

// Sample the nearest Praat frame after the same piecewise linear warp
// used for the spectrum. Interpolating across zero would invent low F0s.
export function clocks(knots, track, programmed, voiced) {
  const measured = [], matched = [], phone = [];
  let j = 0;
  for (let i = 0; i < programmed.length; i++) {
    const t = i * .005;
    while (j + 2 < knots.length && knots[j + 1][0] <= t) j++;
    const [left, a] = knots[j], [right, b] = knots[j + 1];
    const time = a + (b - a) * (t - left) / (right - left);
    const index = Math.round((time - track.start) / track.step);
    const value = t >= left && t < right ? track.hz[index] ?? 0 : 0;
    measured.push(value);
    matched.push(value ? programmed[i] : 0);
    phone.push(voiced[i] ? programmed[i] : 0);
  }
  if (!measured.some(Boolean) || !phone.some(Boolean)) throw Error("Missing voiced frames");
  return { measured, matched, phone };
}

// Recreate the exact m4 target, including its low-band redistribution.
// It remains fixed across both pitches, including when its peaks disagree
// with the measured F0. Check the reconstruction against the deployed path.
function predict(work) {
  const prior = predictor(load(work, "prior/w12"));
  const wide = predictWide(load(work, "out/context-net"));
  const model = load(work, "out/source"), cfg = load(work, "out/sources").d2;
  const control = renderer(work);
  return line => {
    const source = new Singer(line), { score } = source;
    source.excite = excitation(0);
    const inputs = [...frames(line, Math.ceil(source.frames / 240), score.lead, score, 4)];
    const raw = wide(inputs, inputs.map(prior), 1);
    shapeSource(source, raw, inputs, model, { ...cfg, amount: 1 });
    const adjusted = contrast(inputs, raw, details.m4);
    const shape = color(source), excite = source.excite;
    const physical = new Float32Array(source.frames);
    const programmed = [], voiced = [];
    let hz = 0;
    source.excite = function (...args) {
      if (this.position % 120 === 0) {
        const p = score.phones[this.pi], t = this.position / rate;
        programmed.push(this.inc * rate);
        voiced.push(t >= p.start && t < p.end && !!p.voice);
        if (this.position % 240 === 0) hz = p.symbol in vowel ? this.inc * rate : 0;
      }
      return excite.call(this, ...args);
    };
    const predicted = adjusted.map((row, i) => {
      source.read(physical.subarray(i * 240, (i + 1) * 240));
      if (!inputs[i]) return row;
      const target = shape(row, i * 240);
      return hz ? distribute(target, hz, 1) : target;
    });
    const m4 = control("m4", line);
    const replay = project(physical, predicted);
    if (m4.length !== replay.length || !replay.every((s, i) => Math.abs(s - m4[i]) < 1e-6))
      throw Error("The reconstructed m4 target differs from its control");
    return { m4, score, inputs, predicted, programmed, voiced };
  };
}

export function cross(length, seed, tracks, predicted, observed) {
  const pulse = hz => carriers(length, { start: 0, step: .005, hz }, seed).pulse;
  const programmed = pulse(tracks.matched), measured = pulse(tracks.measured);
  return {
    phone: project(pulse(tracks.phone), predicted),
    predictedProgrammed: project(programmed, predicted),
    predictedMeasured: project(measured, predicted),
    teacherProgrammed: project(programmed, observed),
    teacherMeasured: project(measured, observed),
  };
}

function render(work, stage, part) {
  if (stage !== "cross" || !["0", "1", "2", "3"].includes(part)) throw Error("Expected a cross shard");
  const rows = load(work, "manifest"), tracks = load(work, "cross-f0"), output = {};
  const model = predict(work);
  for (let i = +part; i < rows.length; i += 4) {
    const row = rows[i];
    const { line, guesses } = speech(row.text, { dictionary: new Map(row.lexicon) });
    if (guesses.length || line.some((note, j) => note[2] !== row.tokens[j].ipa))
      throw Error("Mismatched teacher phonemes");
    const { m4, score, inputs, predicted, programmed, voiced } = model(line);
    const bytes = readFileSync(join(work, `${i}-teacher.f32`));
    const teacher = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    const spectrum = analyze(teacher);
    const knots = alignment(score, row, load(work, i + "-alignment"), load(work, i + "-edges"), spectrum);
    const at = targets(knots, spectrum);
    const observed = inputs.map((x, j) => x ? at(j * .01) : predicted[j]);
    const pitch = clocks(knots, tracks[i], programmed, voiced);
    const takes = cross(m4.length, 421 + i, pitch, predicted, observed);
    const metrics = { teacher: { samples: teacher.length } };
    for (const [name, pcm] of Object.entries({ m4, ...takes })) {
      metrics[name] = { samples: pcm.length, againstTeacher: compare(pcm, observed),
        againstPrediction: compare(pcm, predicted) };
      writeFileSync(join(work, `cross-${i}-${name}.f32`), pcm);
    }
    writeFileSync(join(work, `cross-${i}-teacher.f32`), teacher);
    const cents = pitch.measured.flatMap((f, j) =>
      f ? [Math.abs(1200 * Math.log2(f / programmed[j]))] : []);
    output[i] = { samples: m4.length, metrics, alignment: {
      anchors: knots.length, measuredVoiced: cents.length, phoneVoiced: pitch.phone.filter(Boolean).length,
      differentVoicing: pitch.phone.filter((f, j) => !!f !== !!pitch.measured[j]).length,
      pitchMaeCents: cents.reduce((a, b) => a + b, 0) / cents.length,
    }};
  }
  writeFileSync(join(work, `cross-${part}-audio.json`), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[3] === "prepare")
    writeFileSync(join(process.argv[2], "manifest.json"), JSON.stringify(manifest(process.argv[2])));
  else render(...process.argv.slice(2));
}
