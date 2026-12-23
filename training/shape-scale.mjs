// Shift the vowel envelope before the pitch projection. The physical
// oscillator and its control history use the requested settings throughout.
import { gestureMix } from "../contour.mjs";
import { vowel } from "../plan.mjs";
import { color } from "../quality.mjs";
import { presets, rate } from "../singer.mjs";
import { SpectralStream } from "../trajectory.mjs";
import { power } from "./phase-blend.mjs";
import { distribute, filtered, filters } from "./phase-filter.mjs";

export const controls = {
  t0: { method: "power", guide: 0 },
  t1: { method: "smooth", guide: 0 },
  t2: { method: "power", guide: 9 },
  t3: { method: "smooth", guide: 9 },
};

const neutral = presets.lyric.scale;
const step = Math.log1p(10000 / 700) / 39;
const hz = Float64Array.from({ length: 40 }, (_, j) => 700 * Math.expm1(step * j));
const width = hz.map((f, j) => (700 + f) * (j === 0 || j === 39 ? 0.5 : 1));
const band = f => Math.min(39, Math.log1p(f / 700) / step);
function ease(x) {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2 * u);
}

// Transport integrated power into neighboring bands. Protect the glottal
// fundamental, and leave the upper noise floor in place.
function transport(row, ratios) {
  const sum = new Float64Array(40);
  for (let i = 0; i < 40; i++) {
    const index = band(hz[i] * ratios[i]);
    const lo = Math.min(38, Math.floor(index));
    const amount = width[i] * 10 ** (row[i] / 10);
    sum[lo] += amount * (1 - (index - lo));
    sum[lo + 1] += amount * (index - lo);
  }
  return sum.map((p, j) => 10 * Math.log10(Math.max(1e-11, p / width[j])));
}

// Shift a smoothed log envelope while leaving its fine structure in place.
function smooth(row, ratios) {
  const broad = Float64Array.from(row, (v, j) =>
    (6 * v + row[Math.max(0, j - 1)] + row[Math.min(39, j + 1)]) / 8);
  return broad.map((v, j) => {
    const index = band(hz[j] / ratios[j]);
    const lo = Math.min(38, Math.floor(index));
    const level = broad[lo] + (index - lo) * (broad[lo + 1] - broad[lo]);
    return row[j] + (level - v);
  });
}

export function warp(row, pitch, formants, scale, cfg) {
  if (scale === neutral) return row;
  const gate = hz.map(f => ease((f / pitch - 1.35) / 1.6) * ease((8800 - f) / 3800));
  const ratios = gate.map(w => (scale / neutral) ** w);
  const result = cfg.method === "power" ? transport(row, ratios) : smooth(row, ratios);
  if (cfg.guide) {
    // Move three broad resonances around the planner's vowel-specific
    // targets. Subtract their neutral responses before adding the new ones.
    for (const f of formants) {
      const radius = 100 + 0.065 * f;
      const response = d => 1 / (1 + (d / radius) ** 2);
      for (let j = 0; j < 40; j++)
        result[j] += cfg.guide * gate[j] *
          (response(hz[j] - scale * f) - response(hz[j] - neutral * f));
    }
  }
  const gain = 10 * Math.log10(power(row) / power(result));
  return Float32Array.from(result, v => Math.max(-110, Math.min(0, v + gain)));
}

export function controlled(source, inputs, rows, cfg) {
  if (source.position || inputs.length !== rows.length || rows.length !== Math.ceil(source.frames / 240))
    throw Error("Expected a fresh Singer and matching 10 ms frames");
  if (source.current.scale === neutral && source.voice.scale === neutral && !source.curves?.scale)
    return filtered(source, inputs, rows, filters.f2);

  const { phones } = source.score;
  const original = source.excite;
  const clock = [];
  source.excite = function (...args) {
    if (this.position % 240 === 0) {
      const phone = phones[this.pi];
      if (phone.symbol in vowel) clock[this.position / 240] = { phone, pitch: rate * this.inc };
    }
    return original ? original.call(this, ...args) : args[0];
  };
  // Apply effort once. Inside vowels the alternate warp replaces the scale
  // term in color(). Other phones keep the existing treatment.
  const shape = color({
    score: source.score,
    controlsAt(center) {
      const v = source.controlsAt(center);
      return clock[center / 240] ? { ...v, scale: neutral } : v;
    },
  });
  function* targets() {
    for (const [i, row] of rows.entries()) {
      if (!inputs[i]) {
        yield row;
        continue;
      }
      const target = shape(row.slice(), 240 * i);
      if (!clock[i]) {
        yield target;
        continue;
      }
      const { phone, pitch } = clock[i];
      const { scale } = source.controlsAt(240 * i);
      yield distribute(warp(target, pitch, phone.formants, scale, cfg), pitch, filters.f2.depth);
    }
  }
  try {
    const stream = new SpectralStream(source, targets(), gestureMix(phones), true);
    const pcm = new Float32Array(stream.frames);
    stream.read(pcm);
    return pcm;
  } finally {
    source.excite = original;
  }
}
