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
import { power } from "./phase-blend.mjs";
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
    const programmed = [], voiced = [], before = [], fundamental = [];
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
      before[i] = target;
      fundamental[i] = hz;
      return hz ? distribute(target, hz, 1) : target;
    });
    const m4 = control("m4", line);
    const replay = project(physical, predicted);
    if (m4.length !== replay.length || !replay.every((s, i) => Math.abs(s - m4[i]) < 1e-6))
      throw Error("The reconstructed m4 target differs from its control");
    return { m4, score, inputs, predicted, programmed, voiced, physical, before, fundamental };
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

const step = Math.log1p(10000 / 700) / 39;
const centers = Float64Array.from({ length: 40 }, (_, j) => 700 * Math.expm1(j * step));

function match(row, reference) {
  const db = 10 * Math.log10(power(reference) / power(row));
  return row.map(v => v + db);
}

// At half height the Gaussian spans about one harmonic spacing.
// Widen it at high frequencies to span adjacent mel bands.
export function swap(before, predicted, observed, pitch, vowelHz) {
  if (!before) return Object.fromEntries(
    ["broad", "broadLevel", "fullShape", "level", "full"].map(name => [name, predicted]));
  const energies = row => centers.map((f, i) =>
    (700 + f) * (i === 0 || i === 39 ? .5 : 1) * 10 ** (row[i] / 10));
  const a = energies(before), b = energies(observed);
  const adjusted = before.map((db, j) => {
    const sigma = Math.max(.5 * pitch, .8 * step * (700 + centers[j]));
    let x = 0, y = 0;
    for (let k = 0; k < centers.length; k++) {
      const w = Math.exp(-.5 * ((centers[k] - centers[j]) / sigma) ** 2);
      x += w * a[k];
      y += w * b[k];
    }
    return db + 10 * Math.log10(y / x);
  });
  // Apply the same pitch projection before changing frame level. This
  // keeps the within-frame shape identical across the two level conditions.
  const target = match(adjusted, before);
  const broad = vowelHz ? distribute(target, vowelHz, 1) : target;
  return {
    level: match(predicted, observed),
    broad: match(broad, predicted), broadLevel: match(broad, observed),
    fullShape: match(observed, predicted), full: observed,
  };
}

function envelope({ physical, before, predicted, programmed, fundamental }, observed) {
  const rows = predicted.map((row, i) =>
    swap(before[i], row, observed[i], programmed[i * 2], fundamental[i]));
  return Object.fromEntries(Object.keys(rows[0]).map(name =>
    [name, project(physical, rows.map(r => r[name]))]));
}

// Match one white noise realization to the physical carrier in a moving
// 10 ms window. Use the same waveform for every mask on this sentence.
function noiseAtLevel(pcm, seed) {
  const noise = new Float32Array(pcm.length);
  const signal = new Float64Array(pcm.length + 1), energy = signal.slice();
  for (let i = 0; i < pcm.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    noise[i] = seed / 2147483648;
    signal[i + 1] = signal[i] + pcm[i] ** 2;
    energy[i + 1] = energy[i] + noise[i] ** 2;
  }
  return noise.map((x, i) => {
    const a = Math.max(0, i - 120), b = Math.min(pcm.length, i + 120);
    return x * Math.sqrt((signal[b] - signal[a]) / Math.max(1e-15, energy[b] - energy[a]));
  });
}

export function maskedCarriers(physical, { measured, phone }, phones, seed) {
  if (phone.length !== Math.ceil(physical.length / 120) || measured.length !== phone.length)
    throw Error("Expected one voicing decision every 5 ms");
  const noise = noiseAtLevel(physical, seed);
  function replace(gate, strength = 1) {
    return physical.map((x, i) => {
      const j = Math.floor(i / 120);
      // Smoothly interpolate the mixing angle between successive 5 ms
      // decisions. At half strength both carriers contribute equal power.
      const u = (i % 120) / 120;
      const amount = gate[j] + u * u * (3 - 2 * u) * ((gate[j + 1] ?? gate[j]) - gate[j]);
      const angle = amount * strength * Math.PI / 2;
      return Math.cos(angle) * x + Math.sin(angle) * noise[i];
    });
  }
  const absent = measured.map(f => +!f);
  let pi = 0;
  const consonant = absent.map((off, i) => {
    const t = i * .005;
    while (pi < phones.length && phones[pi].end <= t) pi++;
    const p = phones[pi];
    return +(off && !!phone[i] && !!p && p.start <= t && !(p.symbol in vowel));
  });
  return { phoneNoise: replace(phone.map(f => +!f)), partialNoise: replace(absent, .5),
    measuredNoise: replace(absent), consonantNoise: replace(consonant) };
}

// Ordinary speech needs only the phone mask. Keep the four-way
// comparison above as the reference for training and parity tests.
export function speechCarrier(physical, phone, seed) {
  const n = physical.length;
  if (phone.length !== Math.ceil(n / 120))
    throw Error("Expected one voicing decision every 5 ms");
  const output = new Float32Array(n);
  // The endpoints of each 10 ms window are at most 240 samples apart.
  // Prefix sums keep the same addition order as noiseAtLevel.
  const signal = new Float64Array(256), energy = new Float64Array(256);
  let power = 0, noisePower = 0;
  for (let i = 0; i < n; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    output[i] = seed / 2147483648;
    power += physical[i] ** 2;
    noisePower += output[i] ** 2;
    signal[(i + 1) & 255] = power;
    energy[(i + 1) & 255] = noisePower;
    // Replace the raw noise once its exclusive right endpoint is ready.
    if (i >= 119) mix(i - 119);
  }
  for (let i = Math.max(0, n - 119); i < n; i++) mix(i);
  return output;

  function mix(i) {
    const a = Math.max(0, i - 120) & 255, b = Math.min(n, i + 120) & 255;
    // Round at the same boundary as the intermediate Float32 noise buffer.
    const noise = Math.fround(output[i] * Math.sqrt((signal[b] - signal[a]) / Math.max(1e-15, energy[b] - energy[a])));
    const j = Math.floor(i / 120), u = (i % 120) / 120;
    const left = +!phone[j], right = +!(phone[j + 1] ?? phone[j]);
    const angle = (left + u * u * (3 - 2 * u) * (right - left)) * Math.PI / 2;
    output[i] = Math.cos(angle) * physical[i] + Math.sin(angle) * noise;
  }
}

function mask({ m4, physical, predicted, score }, pitch, seed) {
  const takes = maskedCarriers(physical, pitch, score.phones, seed);
  const energy = pcm => pcm.reduce((sum, x) => sum + x * x, 0);
  const reference = energy(m4);
  for (const [name, carrier] of Object.entries(takes)) {
    const pcm = project(carrier, predicted);
    const peak = pcm.reduce((max, v) => Math.max(max, Math.abs(v)), 0);
    if (!peak) throw Error("Missing masked audio");
    const gain = Math.min(1 / peak, Math.sqrt(reference / energy(pcm)));
    takes[name] = pcm.map(x => x * gain);
  }
  return takes;
}

function render(work, stage, part) {
  if (!["cross", "envelope", "mask"].includes(stage) || !["0", "1", "2", "3"].includes(part))
    throw Error("Expected a diagnostic shard");
  const rows = load(work, "manifest"), tracks = load(work, "cross-f0"), output = {};
  const model = predict(work);
  for (let i = +part; i < rows.length; i += 4) {
    const row = rows[i];
    const { line, guesses } = speech(row.text, { dictionary: new Map(row.lexicon) });
    if (guesses.length || line.some((note, j) => note[2] !== row.tokens[j].ipa))
      throw Error("Mismatched teacher phonemes");
    const source = model(line);
    const { m4, score, inputs, predicted, programmed, voiced } = source;
    const bytes = readFileSync(join(work, `${i}-teacher.f32`));
    const teacher = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    const spectrum = analyze(teacher);
    const knots = alignment(score, row, load(work, i + "-alignment"), load(work, i + "-edges"), spectrum);
    const at = targets(knots, spectrum);
    const observed = inputs.map((x, j) => x ? at(j * .01) : predicted[j]);
    const pitch = clocks(knots, tracks[i], programmed, voiced);
    const takes = stage === "envelope" ? envelope(source, observed)
      : stage === "mask" ? mask(source, pitch, 421 + i)
      : cross(m4.length, 421 + i, pitch, predicted, observed);
    const metrics = { teacher: { samples: teacher.length } };
    for (const [name, pcm] of Object.entries({ m4, ...takes })) {
      metrics[name] = { samples: pcm.length, againstTeacher: compare(pcm, observed),
        againstPrediction: compare(pcm, predicted) };
      writeFileSync(join(work, `${stage}-${i}-${name}.f32`), pcm);
    }
    writeFileSync(join(work, `${stage}-${i}-teacher.f32`), teacher);
    const cents = pitch.measured.flatMap((f, j) =>
      f ? [Math.abs(1200 * Math.log2(f / programmed[j]))] : []);
    output[i] = { samples: m4.length, metrics, alignment: {
      anchors: knots.length, measuredVoiced: cents.length, phoneVoiced: pitch.phone.filter(Boolean).length,
      differentVoicing: pitch.phone.filter((f, j) => !!f !== !!pitch.measured[j]).length,
      pitchMaeCents: cents.reduce((a, b) => a + b, 0) / cents.length,
    }};
  }
  writeFileSync(join(work, `${stage}-${part}-audio.json`), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[3] === "prepare")
    writeFileSync(join(process.argv[2], "manifest.json"), JSON.stringify(manifest(process.argv[2])));
  else render(...process.argv.slice(2));
}
