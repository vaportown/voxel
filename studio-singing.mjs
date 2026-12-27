// Prepare one English phrase on a CPU worker. The acoustic models need up
// to 120 ms of future context and the pitch correction needs the whole vowel.
import {
  contextDimensions,
  frames,
  predictor,
  setSungPitch,
} from "./contour.mjs";
import { balanceRelease } from "./releases.mjs";
import { singHarmonics, width, centers } from "./harmonics.mjs";
import { contactFeatures } from "./contacts.mjs";
import {
  carrier,
  correct,
  fullDepth,
  nuclei,
  subtract,
} from "./singing-core.mjs";
import { analyze, reconstruct } from "./trajectory.mjs";
import { rate, presets } from "./singer.mjs";
import song from "./song-profile.mjs";
import speech from "./english-speech.mjs";
import { contrast } from "./cpu/acoustic.mjs";
import { unpack } from "./cpu/ensemble.mjs";
import { power, distribute } from "./cpu/waveform.mjs";

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
function smooth(u) {
  const x = clamp(u, 0, 1);
  return x * x * (3 - 2 * x);
}

const hzTable = Float64Array.from(
  { length: 40 },
  (_, k) => 700 * Math.expm1((k * Math.log1p(10000 / 700)) / 39),
);
const noiseBand = centers.map((hz) =>
  clamp(
    Math.round((39 * Math.log1p(hz / 700)) / Math.log1p(10000 / 700)),
    1,
    38,
  ),
);
const prior = predictor(speech.prior),
  sung = predictor(song);
let ensemble;

function articulation(inputs, phones) {
  ensemble ??= unpack(speech.packed, 1);
  const { dynamic, broad, adjust } = ensemble;
  const contact = contactFeatures(phones);
  // Use the actual singing clock, including ties and rests. Append the
  // consonant contacts in place of the 12 note features for speech.
  const cues = inputs.map((x, i) => {
    if (!x) return null;
    const extra = contact(i * 0.01);
    const y = new Float32Array(contextDimensions + extra.length);
    y.set(x.subarray(0, contextDimensions));
    y.set(extra, contextDimensions);
    return y;
  });
  const base = cues.map(prior);
  const detail = dynamic(cues, base, 1),
    body = broad(cues, base, 1);
  for (let i = 0; i < cues.length; i++)
    if (cues[i]) {
      const row = detail[i];
      for (let k = 0; k < row.length; k++)
        row[k] += clamp((body[i][k] - row[k]) * 0.4, -3, 3);
      adjust(row, cues[i]);
    }
  return contrast(cues, detail, { band: 0.23, motion: 0.46 });
}

const match = (a, b) => 10 * Math.log10(power(a) / power(b));

// The recording adapter supplies the same carrier with its own timed gestures.
export function shapeSinging(
  { score, cycles, pcm, breathCurve },
  breath = 0.33,
  seed = 7849,
) {
  const groups = nuclei(score),
    count = Math.ceil(pcm.length / 240);
  const inputs = [...frames(null, count, score.lead, score, 3)];
  const context = articulation(inputs, score.phones);
  const dry = analyze(pcm);
  const controls = new Float32Array((count + 1) * width);
  const wet = new Float32Array(count + 1);
  let cursor = 0,
    last = 220;
  const targets = inputs.map((x, i) => {
    controls[i * width] = last;
    if (!x) return context[i];
    const t = i * 0.01;
    while (score.phones[cursor]?.end <= t) cursor++;
    const p = score.phones[cursor],
      g = groups.get(p.group);
    const core = g
      ? smooth((Math.min(t - g.start, g.end - t) - 0.005) / 0.068)
      : 0;
    const a = Math.max(0, i * 240 - 60),
      b = Math.min(pcm.length, i * 240 + 60);
    const hz = (rate * (cycles[b] - cycles[a])) / (b - a);
    if (hz > 0) setSungPitch(x, 69 + 12 * Math.log2(hz / 440));

    // Keep the song model's energy trajectory. Match the context and tract
    // spectra to it before blending so a change of colour cannot set gain.
    const guide = sung(x),
      row = context[i];
    const adjust = match(guide, row),
      tone = match(guide, dry[i]);
    const strength = 0.95 - 0.22 * core;
    // Shape pressure over a vowel, including tied notes. Vary its
    // brightness and air together, independently of pitch vibrato.
    const height = smooth((hz - 210) / 250);
    const travel = core && g ? (t - g.start) / (g.end - g.start) : 0;
    const settle = Math.sin(Math.PI * travel);
    const pressure =
      0.54 * Math.sin(2 * Math.PI * (3.1 * t + 0.07 * Math.cos(t * 8))) +
      0.46 * Math.sin(t * 37);
    const colour =
      0.75 * pressure + 0.45 * Math.sin(t * 7.88) + 0.55 * Math.cos(t * 14.3);
    const hiss = "sʃʒz".includes(p.symbol);
    const level =
      (clamp(-adjust, -5, 5) * 0.48 + (hiss ? 0 : 2.1)) * (1 - core) +
      (-1.2 + 0.74 * pressure + 1.7 * (settle - 0.5) - 1.25 * travel) * core;
    let shape = guide.map((v, j) => {
      const target = v + strength * (row[j] + adjust - v);
      const blend = 0.57 * core * clamp(dry[i][j] + tone - target, -16, 16);
      const f = hzTable[j];
      const treble = (8.5 + 1.5 * colour) * smooth((f - 2900) / 3500) * core;
      const tilt =
        (0.6 + 0.4 * height) *
        (-0.5 + 1.6 * colour) *
        smooth((f - 420) / 900) *
        core;
      const presence =
        1.4 * smooth((f - 400) / 800) * (1 - 0.9 * smooth((f - 1800) / 1400));
      return target + blend + presence + treble + tilt;
    });
    if (hz > 0 && core > 0) shape = distribute(shape, hz, core * 0.9);
    const pressureDb = clamp(-tone - 4, -5, 5);
    const db = match(guide, shape) + level + 0.34 * core * pressureDb;
    const target = shape.map((v) => clamp(v + db, -110, 0));
    if (hz > 0) last = controls[i * width] = clamp(hz, 40, 1800);
    if (core && hz > 0) {
      const offset = i * width;

      // Mean bin power is calibrated to a full-scale sinusoid with a
      // 720-sample Hann on a 1024-point FFT. Undo its window gain.
      const level = Math.sqrt(power(target) / ((3 * 1024) / 720));
      // Integrate each estimated band at its nearest harmonic.
      // Retain the glottal source and layer a quieter pitched voice behind it.
      wet[i] = core * 0.16;
      let total = 0;
      for (let j = 0; j < 40; j++) {
        const f = hzTable[j],
          h = clamp(Math.round(f / hz), 1, 24);
        if (h * hz > 10400) continue;
        const tilt =
          (h === 1 ? 1 : h < 4 ? 1.15 : 0.89) *
          10 ** (0.1 * colour * Math.sin(j * 0.52));
        const p =
          10 ** (target[j] / 10) *
          (700 + f) *
          (j === 0 || j === 39 ? 0.5 : 1) *
          tilt;
        controls[offset + h] += p;
        total += p;
      }
      // Keep a quiet harmonic shoulder on high, narrow vowels.
      for (let h = 2; h <= 9; h++) {
        const floor =
          controls[offset + 1] *
          height *
          (1 + 0.55 * pressure) *
          (0.08 / h ** 1.45);
        const extra = Math.max(0, floor - controls[offset + h]);
        controls[offset + h] += extra;
        total += extra;
      }
      for (let h = 1; h <= 24; h++)
        controls[offset + h] = Math.min(
          1,
          Math.sqrt(controls[offset + h] / (total + 1e-12)) * level * wet[i],
        );
      let sum = 0;
      // The upper bands of breath follow the vowel spectrum, while
      // voiced consonants and the release keep their own noise.
      for (let k = 0; k < centers.length; k++) {
        const j = noiseBand[k];
        const envelope = (target[j - 1] + 2 * target[j] + target[j + 1]) / 4;
        const amount =
          smooth((centers[k] - 1300) / 2110) * 10 ** (envelope / 36);
        controls[offset + k + 25] = amount;
        sum += amount * amount;
      }
      const air = breathCurve?.[i] ?? breath;
      const gain =
        (core *
          Math.min(0.46, (0.59 + 0.16 * pressure + 0.15 * travel) * air) *
          level) /
        Math.sqrt(sum + 1e-12);
      for (let k = 25; k < width; k++)
        controls[offset + k] = Math.min(1, controls[offset + k] * gain);
    }
    return target;
  });
  const out = reconstruct(pcm, targets);
  const result = subtract(
    correct(out, cycles, groups, "upper"),
    cycles,
    groups,
    fullDepth,
  );
  controls[count * width] = last;
  const partials = singHarmonics(controls, pcm.length, seed);
  for (let i = 0; i < result.length; i++) {
    const j = Math.floor(i / 240),
      t = i / 240 - j;
    const v = wet[j] + t * (wet[j + 1] - wet[j]);
    result[i] = (1 - v) * result[i] + partials[i];
  }
  balanceRelease(result, { score, pcm });
  for (let i = 0; i < result.length; i++) {
    const v = result[i];
    if (!Number.isFinite(v)) throw Error("Invalid studio singing sample");
    if (Math.abs(v) > 0.88)
      result[i] =
        Math.sign(v) * (0.88 + 0.12 * Math.tanh((Math.abs(v) - 0.88) / 0.12));
  }
  return result;
}

export function renderStudioSinging(line, voice = {}) {
  if (
    !voice ||
    typeof voice !== "object" ||
    ![Object.prototype, null].includes(Object.getPrototypeOf(voice)) ||
    Reflect.ownKeys(voice).some((key) => typeof key !== "string")
  )
    throw TypeError("Expected a voice settings object");
  return shapeSinging(
    carrier(line, voice, 30),
    voice.breath ?? presets.lyric.breath,
    voice.seed ?? 1,
  );
}
