// Split vowel power between two independent three-pass projections.
// The main carrier keeps the tract, consonant releases and oscillator phase.
// The second carrier supplies aspiration through a separate noise filter.
import { vowelEdge } from "./nuclei.mjs";
import { applyDispersion } from "./dispersion.mjs";
import { applyJet } from "./jet.mjs";
import { applyBar } from "./bar.mjs";
import { applyCycle } from "./cycle-power.mjs";
import { gestureMix } from "../contour.mjs";
import { vowel } from "../plan.mjs";
import { color } from "../quality.mjs";
import { presets, rate } from "../singer.mjs";
import { warp } from "./shape-scale.mjs";
import { distribute } from "./phase-filter.mjs";
import { project } from "./phase-oracle.mjs";
import { maskedCarriers } from "./shape-oracle.mjs";

export const voicing = {
  uv0: { pitch: "x3", unvoiced: 1 },
  uv1: { pitch: "x3", unvoiced: .5 },
  uv2: { pitch: "rp2", unvoiced: 1 },
  uv3: { pitch: "rp2", unvoiced: .5 },
};

export const sources = {
  z0: { crossover: 2600, aligned: false },
  z1: { crossover: 4400, aligned: false },
  z2: { crossover: 6800, aligned: false },
  z3: { crossover: 2600, aligned: true },
  z4: { crossover: 4400, aligned: true },
  z5: { crossover: 6800, aligned: true },
};

const centers = Float64Array.from({ length: 40 }, (_, j) =>
  700 * Math.expm1(j * Math.log1p(10000 / 700) / 39));

export function splitPower(target, gate, breath, crossover) {
  const tone = target.slice(), air = new Float32Array(40).fill(-120);
  if (!gate) return [tone, air];
  for (let j = 0; j < 40; j++) {
    const odds = (0.002 + (centers[j] / crossover) ** 4) * (breath / 0.24) ** 2;
    const share = gate * odds / (1 + odds);
    if (share > 0) {
      tone[j] = Math.max(-120, target[j] + 10 * Math.log10(1 - share));
      air[j] = Math.max(-120, target[j] + 10 * Math.log10(share));
    }
  }
  return [tone, air];
}

// Keep phase across phoneme boundaries. A symmetric one-cycle average
// removes alternating pulses only in the interior of a vowel.
function align(signal, cycles, gate) {
  const raw = signal.slice();
  let left = 0, right = 0;
  function sample(i, phase) {
    const u = (phase - cycles[i]) / (cycles[i + 1] - cycles[i]);
    return raw[i] + u * (raw[i + 1] - raw[i]);
  }
  for (let i = 0; i < signal.length; i++) {
    if (!gate[i]) continue;
    const phase = cycles[i];
    if (phase - 1 < cycles[0] || phase + 1 > cycles.at(-1)) continue;
    while (cycles[left + 1] < phase - 1) left++;
    while (cycles[right + 1] < phase + 1) right++;
    const adjacent = sample(left, phase - 1) + sample(right, phase + 1);
    signal[i] += 0.25 * gate[i] * (adjacent - 2 * raw[i]);
  }
}

export function synthesize(source, inputs, adjusted, config) {
  const { frames, score } = source;
  if (source.position || adjusted.length !== inputs.length || adjusted.length !== Math.ceil(frames / 240))
    throw Error("Expected a fresh Singer and matching 10 ms frames");
  const { unvoiced, excitation } = config;
  const pulseGain = excitation && new Float32Array(frames);
  if (unvoiced !== undefined && unvoiced !== 1 && unvoiced !== .5)
    throw Error("Expected half or full unvoiced noise power");
  // Use a separate stream without advancing the physical noise generator.
  const seed = (source.rng ^ 0x9e3779b9) | 0;
  const phone = unvoiced && [];
  const shape = color(source), mix = gestureMix(score.phones);
  const mode = config.scaleMode;
  const neutral = presets.lyric.scale;
  // Keep effort and apply the alternate tract shift exactly once, before
  // pitch projection and the split into periodic and aspiration targets.
  const unscaled = mode && color({
    score,
    controlsAt: center => ({ ...source.controlsAt(center), scale: neutral }),
  });
  const physical = new Float32Array(frames), dry = mix && new Float32Array(frames);
  const noise = new Float32Array(frames), gate = new Float32Array(frames);
  const cycles = new Float64Array(frames);
  const toneTargets = [], noiseTargets = [];
  const original = source.excite;
  let wraps = 0, prior = 0, hz = 0, formants;
  source.excite = function (output, pulse, white, flow) {
    const i = this.position;
    if (this.phase < prior) wraps++;
    prior = this.phase;
    cycles[i] = wraps + prior;
    if (pulseGain) pulseGain[i] = this.pulseGain;
    noise[i] = white * (0.06 + 0.06 * flow);
    const p = score.phones[this.pi];
    const voiced = p.symbol in vowel;
    if (phone && i % 120 === 0) {
      const t = i / rate;
      phone.push(t < p.start || t >= p.end || p.voice ? 1 : 0);
    }
    if (i % 240 === 0) {
      hz = voiced ? this.inc * rate : 0;
      formants = p.formants;
    }
    if (voiced) {
      const edge = vowelEdge(p, i / rate, config.continuous);
      const u = Math.min(1, Math.max(0, (edge - 0.015) / 0.015));
      gate[i] = u * u * (3 - 2 * u);
    }
    return original ? original.call(this, output, pulse, white, flow) : output;
  };
  try {
    for (const [i, row] of adjusted.entries()) {
      const start = i * 240;
      source.readPair(physical.subarray(start, start + 240), dry?.subarray(start, start + 240));
      if (!inputs[i]) {
        toneTargets.push(row);
        noiseTargets.push(new Float32Array(40).fill(-120));
        continue;
      }
      const { breath, roughness, scale } = source.controlsAt(start);
      let bands = shape(row.slice(), start);
      if (mode && hz && scale !== neutral) {
        const u = mode.revert ? Math.min(1, Math.max(0, (hz - 220) / 60)) : 0;
        if (u < 1) {
          const shifted = warp(unscaled(row.slice(), start), hz, formants, scale, mode);
          const blend = u * u * (3 - 2 * u);
          if (blend) {
            for (let j = 0; j < shifted.length; j++)
              shifted[j] += blend * (bands[j] - shifted[j]);
          }
          bands = shifted;
        }
      }
      const target = distribute(bands, hz, hz ? 1 : 0);
      // Preserve intentional alternate-cycle roughness.
      for (let k = start; k < Math.min(start + 240, frames); k++) gate[k] *= 1 - roughness;
      const [tone, air] = splitPower(target, gate[start], breath, config.crossover);
      if (config.periodicity) applyCycle(tone, air, inputs[i], hz > 0, config.periodicity);
      toneTargets.push(tone);
      noiseTargets.push(air);
    }
  } finally {
    source.excite = original;
  }
  // Both inputs to the diagnostic use planned voicing here. Keep the air
  // filter, dry gestures and target levels fixed across the two powers.
  let carrier = physical;
  if (phone) {
    const masks = maskedCarriers(physical, { phone, measured: phone }, score.phones, seed);
    carrier = unvoiced === 1 ? masks.phoneNoise : masks.partialNoise;
  }
  if (excitation)
    carrier = excitation({ carrier, physical, noise, cycles, pulseGain, phones: score.phones });
  const pcm = project(carrier, toneTargets), aspiration = project(noise, noiseTargets);
  if (config.aligned) align(pcm, cycles, gate);
  if (config.phaseShift) applyDispersion(pcm, cycles, score.phones, config.phaseShift);
  for (let i = 0; i < frames; i++) {
    let wet = pcm[i] + aspiration[i];
    if (Math.abs(wet) > 0.9)
      wet = Math.sign(wet) * (0.9 + 0.1 * Math.tanh((Math.abs(wet) - 0.9) * 10));
    pcm[i] = mix ? dry[i] + mix(i) * (wet - dry[i]) : wet;
  }
  if (config.jet) applyJet(pcm, cycles, score.phones, config.jet);
  if (config.bar) applyBar(pcm, cycles, score.phones, config.bar);
  return pcm;
}
