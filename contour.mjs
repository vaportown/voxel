// Predict the spectral envelope from the same timed phones used by the
// oscillator. No recording, word ID, or teacher feature enters inference.
import { plan, vowel } from "./plan.mjs";
import { contactDimensions, contactFeatures } from "./contacts.mjs";
import { rate } from "./tract.mjs";
import { reconstruct } from "./trajectory.mjs";
const alphabet = [..."aeiouɑæɒɔəɚɛɝɪʊʌbdfhɡjklmnŋpɹstvwzðʃʒθ"];
// Keep the trained input columns and their order. These channels give
// neighboring frames a related contact or vowel instead of the rest token.
// The renderer keeps the actual gesture for the phone itself.
const proxies = { ɾ: "d", ʔ: "t", ɜ: "ə" };
function channel(symbol) {
  if (symbol === undefined) return 0;
  const index = alphabet.indexOf(proxies[symbol] ?? symbol);
  if (index < 0) throw Error("Missing spectrum channel for " + symbol);
  return index + 1;
}

// The models never saw taps, glottal closures, syllabic consonants, open
// mid /ɜ/, or nasalized vowels. Keep the physical source through closures
// and most of the source through resonant gestures. Fade in adjacent phones
// for 12 ms. Group abutting gestures to avoid a wet spike at the boundary.
export function gestureMix(phones) {
  const spans = [];
  for (const p of phones) {
    if (!(p.symbol in proxies || p.syllabic || (p.nasal && p.symbol in vowel)))
      continue;
    const last = spans.at(-1);
    const begin = p.start * rate,
      end = p.end * rate;
    const depth = p.symbol === "ɾ" || p.symbol === "ʔ" ? 1 : 0.8;
    if (last && begin <= last.end + 1e-6 && depth === last.depth)
      last.end = end;
    else spans.push({ begin, end, depth });
  }
  if (!spans.length) return;
  const fade = 0.012 * rate;
  let i = 0;
  return (sample) => {
    while (i < spans.length && sample >= spans[i].end + fade) i++;
    let blend = 0;
    for (let j = i; j < spans.length && sample > spans[j].begin - fade; j++) {
      const { begin, end, depth } = spans[j];
      const u = Math.max(0, begin - sample, sample - end) / fade;
      blend = Math.max(blend, depth * (1 - u * u * (3 - 2 * u)));
    }
    return 1 - blend;
  };
}

const width = alphabet.length + 2;
const offsets = [-0.06, -0.025, 0, 0.025, 0.06];
const extra = 10;
export const dimensions = offsets.length * width + extra;

const side = alphabet.length + 1;
const stops = "ptkbdɡ";
export const contextDimensions = dimensions + 2 * side + 18 + stops.length;

// Singing appends score information. The v2 speech vectors remain an
// exact prefix, so fitting can start with their weights and zero new inputs.
export const sungDimensions = contextDimensions + 12;
export const transitionDimensions = contextDimensions + contactDimensions;

function inputWidth(version) {
  if (version === 1) return dimensions;
  if (version === 2) return contextDimensions;
  if (version === 3) return sungDimensions;
  if (version === 4) return transitionDimensions;
  throw Error("Unknown contour version");
}

// A glide or bend changes all five pitch inputs together.
export function setSungPitch(x, midi) {
  const pitch = Math.max(-1, Math.min(1, (midi - 60) / 18));
  x[contextDimensions] = pitch;
  x[contextDimensions + 1] = pitch * pitch;
  for (let j = 0; j < 3; j++)
    x[contextDimensions + 9 + j] = Math.max(0, 1 - Math.abs(midi - (48 + j * 12)) / 12);
}

function scoreFeatures(score) {
  const { notes } = score;
  const first = new Map();
  for (const [i, note] of notes.entries()) {
    if (note.speech) throw Error("Expected a singing score");
    if (!note.hold) first.set(note.group, i);
  }
  let index = 0;
  return (x, group, time) => {
    index = Math.max(index, first.get(group));
    while (notes[index + 1]?.group === group && notes[index].end <= time)
      index++;
    const n = notes[index];
    setSungPitch(x, n.pitch);
    const duration = n.end - n.start;
    x.set(
      [
        Math.min(1, duration),
        Math.min(1, group.end - group.start),
        Math.max(0, Math.min(1, (time - n.start) / duration)),
        Math.max(0, Math.min(1, (time - group.start) / 0.3)),
        Math.max(0, Math.min(1, (group.finish - time) / 0.3)),
        +n.hold,
        +!!notes[index + 1]?.hold,
      ],
      contextDimensions + 2,
    );
  };
}

// Each stop consists of a closure and release with one place of articulation.
// Look through equal symbols in linear time, stopping at every scored rest.
function neighbors(phones, step) {
  const result = new Array(phones.length);
  for (let i = step < 0 ? 0 : phones.length - 1; phones[i]; i -= step) {
    const p = phones[i],
      adjacent = phones[i + step];
    if (!(step < 0 ? adjacent : p)?.linked) continue;
    result[i] = adjacent.symbol === p.symbol ? result[i + step] : adjacent;
  }
  return result;
}

const near = (distance) => Math.max(0, 1 - distance / 0.075);
function context(x, p, left, right, t) {
  const g = p.group;
  const entry = near(t - p.start),
    exit = near(p.end - t);
  // A distant neighbour contributes less during a long sustained vowel.
  x[dimensions + channel(left?.symbol)] = 0.2 + entry;
  x[dimensions + side + channel(right?.symbol)] = 0.2 + exit;
  const consonant = !p.syllabic && !(p.symbol in vowel);
  x.set(
    [
      entry ** 2,
      exit ** 2,
      near(t - g.begin),
      near(g.finish - t),
      +(t < g.start),
      +(consonant && t >= g.start),
      Math.min(1, g.onset.length / 3),
      Math.min(1, g.coda.length / 3),
      +(!!left && left.group !== g),
      +(!!right && right.group !== g),
      +(consonant && !!left && !left.syllabic && !(left.symbol in vowel)),
      +(consonant && !!right && !right.syllabic && !(right.symbol in vowel)),
      +p.nasal,
      +!!p.aspirated,
      +!!p.damped,
      p.roundAt === undefined ? 0 : near(p.roundAt - t),
      (p.releaseHz ?? p.noise?.[0] ?? 0) / 6000,
      (p.noise?.[2] ?? 0) * 2,
    ],
    dimensions + 2 * side,
  );
  // The v1 prefix represents every release by one shared burst channel.
  if (p.burst)
    x[contextDimensions - stops.length + stops.indexOf(p.symbol)] = 2;
}

export function* frames(
  line,
  count,
  lead = 0.2,
  score = plan(line, lead),
  version = 1,
) {
  const inputs = inputWidth(version);
  if (version === 4 && score.notes.some((n) => !n.speech))
    throw Error("The transition model requires a speech score");
  const { phones } = score;
  const transitions = version === 4 && contactFeatures(phones);
  const musical = version === 3 && scoreFeatures(score);
  const left = version >= 2 && neighbors(phones, -1);
  const right = version >= 2 && neighbors(phones, 1);
  const cursor = offsets.map(() => 0);
  for (let frame = 0; frame < count; frame++) {
    const t = frame * 0.01;
    const x = new Float32Array(inputs);
    let current;
    for (const [j, offset] of offsets.entries()) {
      const time = t + offset;
      while (cursor[j] < phones.length && phones[cursor[j]].end <= time)
        cursor[j]++;
      const p = phones[cursor[j]];
      const active = p && time >= p.start;
      const index = active ? (p.burst ? width - 1 : channel(p.symbol)) : 0;
      x[j * width + index] = j === 2 ? 2 : 1;
      if (active && j === 2) current = p;
    }
    if (!current) {
      yield null;
      continue;
    }
    const { start, end, group: g, burst, voice } = current;
    const u = (t - start) / (end - start);
    x.set(
      [
        u,
        1 - u,
        Math.min(1, (t - start) / 0.04),
        Math.min(1, (end - t) / 0.04),
        Math.min(2, (end - start) / 0.1),
        +!!burst,
        voice,
        g.speech?.gain ?? 1,
        +g.attack,
        +g.release,
      ],
      dimensions - extra,
    );
    if (version >= 2) context(x, current, left[cursor[2]], right[cursor[2]], t);
    if (musical) musical(x, g, t);
    if (transitions) x.set(transitions(t), contextDimensions);
    yield x;
  }
}

export function predictor(model) {
  if (
    ![1, 2, 3, 4].includes(model?.version) ||
    !Array.isArray(model.layers) ||
    model.layers.length !== 3
  )
    throw Error("Expected a three-layer speech model");
  const expected = inputWidth(model.version);
  let input = expected;
  const layers = model.layers.map(({ w, b, s }, i) => {
    if (
      !Array.isArray(b) ||
      !b.length ||
      b.length > 128 ||
      (i === 2 && b.length !== 40) ||
      !b.every((x) => Number.isFinite(x) && Math.abs(x) < 100) ||
      !Array.isArray(w) ||
      w.length !== input * b.length ||
      !w.every((x) => Number.isInteger(x) && Math.abs(x) <= 127) ||
      !Number.isFinite(s) ||
      s <= 0 ||
      s > 1
    )
      throw Error("Invalid speech model weights");
    input = b.length;
    return { weights: Float32Array.from(w, (x) => x * s), bias: b.slice() };
  });
  return (features) => {
    if (features === null) return new Float32Array(40).fill(-120);
    if (features?.length !== expected)
      throw Error("Wrong contour feature count");
    let x = features;
    for (const [layer, { weights, bias }] of layers.entries()) {
      const y = new Float32Array(bias.length);
      let k = 0;
      for (let j = 0; j < y.length; j++) {
        let value = bias[j];
        for (let i = 0; i < x.length; i++) value += weights[k++] * x[i];
        y[j] =
          layer === 2
            ? Math.min(0, Math.max(-110, value * 20 - 60))
            : value / (1 + Math.exp(-value));
      }
      x = y;
    }
    return x;
  };
}

export function shapeSpeech(line, pcm, model, amount = 1, lead = 0.2) {
  const predict = predictor(model);
  const score = plan(line, lead);
  const spectra = Array.from(
    frames(line, Math.ceil(pcm.length / 240), lead, score, model.version),
    predict,
  );
  return reconstruct(pcm, spectra, amount, gestureMix(score.phones));
}
