// Change only the upper harmonics of the projected tone. Run after cycle
// alignment, before adding independently filtered aspiration.
import { vowel } from "../plan.mjs";
import { rate } from "../tract.mjs";

const seed = 0x9e3779b9;
// Keep phase and aspiration interventions separable. The aspiration
// settings use the frozen periodicity head from the preceding experiment.
export const selective = {
  pa0: { mix: { blend: .02 } },
  pa1: { mix: { blend: .04 } },
  pa2: { mix: { blend: .07, region: "consonant" } },
  pa3: { mix: { blend: .07, region: "edge" } },
  pa4: { mix: { blend: .07, lowerBand: 1 } },
  pa5: { mix: { blend: .07, lowerBand: 2 } },
  pa6: { mix: { blend: .07, lowerBand: 1, region: "edge" } },
  pa7: { mix: { blend: .07, lowerBand: 1, region: "consonant" } },
};

export const dispersion = {
  pd0: { first: 2, last: 8, radians: .35, seed },
  pd1: { first: 2, last: 8, radians: 1, seed },
  pd2: { first: 4, last: 12, radians: .5, seed },
  pd3: { first: 4, last: 12, radians: 1.2, seed },
  pd4: { first: 2, last: 8, radians: .45, smooth: true },
  pd5: { first: 2, last: 8, radians: 1, smooth: true },
};

const tau = 2 * Math.PI;

// Each frame spans two periods with a Hann window. The advancing phase
// gives both the window weight and all harmonic phasors by recurrence.
// Only half a cosine sweeps across each hop. The two-period Hann
// window reaches the next frame exactly once per oscillator cycle.
function leftWeight(fraction) {
  return .5 + .5 * Math.cos(Math.PI * fraction);
}

function analyze(x, clock, count, last) {
  const frames = Array.from({ length: count + 1 }, () => new Float64Array(2 * last));
  const cos = new Float64Array(x.length), sin = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const step = i ? clock[i] - clock[i - 1] : clock[1] - clock[0];
    if (!(step > 0 && last * step < .5)) return;
    const phase = clock[i] - clock[0], j = Math.floor(phase);
    if (j >= count) break;
    const c = cos[i] = Math.cos(tau * phase), s = sin[i] = Math.sin(tau * phase);
    // Integrate in cycles, so a pitch glide doesn't bias one side of a frame.
    const leftShare = leftWeight(phase - j);
    const a = 2 * leftShare * x[i] * step, b = 2 * (1 - leftShare) * x[i] * step;
    const left = frames[j], right = frames[j + 1];
    let re = c, im = -s;
    for (let k = 0; k < left.length; k += 2) {
      left[k] += a * re;
      left[k + 1] += a * im;
      right[k] += b * re;
      right[k + 1] += b * im;
      const next = re * c + im * s;
      im = im * c - re * s;
      re = next;
    }
  }
  // Ignore incomplete analysis windows. Their neighbors fade to zero.
  frames[0].fill(0);
  frames[count].fill(0);
  return { frames, cos, sin };
}

function rotate(frames, { first, last, radians, smooth }, state) {
  const out = frames.map(row => row.slice());
  const angles = new Float64Array(frames.length);
  for (let h = first; h <= last; h++) {
    const k = 2 * (h - 1);
    for (let j = 1; j < frames.length - 1; j++) {
      const row = frames[j];
      if (smooth) {
        // Use relative phase to remove a common change in pulse timing.
        angles[j] = Math.atan2(row[k + 1], row[k]) - h * Math.atan2(row[1], row[0]);
      } else {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        angles[j] = state / 2147483648 - 1;
      }
    }
    for (let j = 1; j < frames.length - 1; j++) {
      const mid = angles[j], prev = angles[j - 1], next = angles[j + 1];
      // Pull toward neighboring phases on the unit circle, or apply a
      // seeded three-frame moving average. Both are bounded in radians.
      const offset = smooth
        ? (j === 1 || j === frames.length - 2 ? 0 : (Math.sin(prev - mid) + Math.sin(next - mid)) / 2)
        : (prev + 2 * mid + next) / 4;
      const c = Math.cos(radians * offset), s = Math.sin(radians * offset);
      const row = frames[j];
      out[j][k] = row[k] * c - row[k + 1] * s;
      out[j][k + 1] = row[k] * s + row[k + 1] * c;
    }
  }
  return out;
}

// Overlap-add can leak some upper energy into H1 during slides. Project
// away both fundamental quadratures, tapering the correction at the ends.
function protect(signal, cos, sin, fade) {
  let cc = 0, cs = 0, ss = 0, re = 0, im = 0;
  for (let i = 0; i < signal.length; i++) {
    const c = cos[i], s = sin[i];
    cc += fade[i] * c * c;
    cs += fade[i] * c * s;
    ss += fade[i] * s * s;
    re += signal[i] * c;
    im += signal[i] * s;
  }
  const det = cc * ss - cs * cs;
  const a = (re * ss - im * cs) / det, b = (im * cc - re * cs) / det;
  for (let i = 0; i < signal.length; i++) signal[i] -= fade[i] * (a * cos[i] + b * sin[i]);
}

function disperse(x, clock, config, state) {
  const count = Math.floor(clock.at(-1) - clock[0]);
  if (!(count >= 4 && count < x.length / 2)) return;
  const bank = analyze(x, clock, count, config.last);
  if (!bank) return;
  const { frames, cos, sin } = bank;
  const rotated = rotate(frames, config, state);
  const original = new Float64Array(x.length), changed = new Float64Array(x.length);
  const fade = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const phase = clock[i] - clock[0], j = Math.floor(phase);
    if (j >= count) break;
    const c = cos[i], s = sin[i], a = leftWeight(phase - j), b = 1 - a;
    fade[i] = j === 0 ? b : j === count - 1 ? a : 1;
    const l = frames[j], r = frames[j + 1], p = rotated[j], q = rotated[j + 1];
    let re = c, im = -s;
    for (let k = 2; k < l.length; k += 2) {
      const next = re * c + im * s;
      im = im * c - re * s;
      re = next;
      if (k < 2 * (config.first - 1)) continue;
      original[i] += (a * l[k] + b * r[k]) * re + (a * l[k + 1] + b * r[k + 1]) * im;
      changed[i] += (a * p[k] + b * q[k]) * re + (a * p[k + 1] + b * q[k + 1]) * im;
    }
  }
  protect(original, cos, sin, fade);
  protect(changed, cos, sin, fade);
  // Match total power with a single gain on the rotated partials. Preserve
  // the residual, including frication and any subharmonic components.
  let a = 0, b = 0, c = 0;
  for (let i = 0; i < x.length; i++) {
    a += changed[i] ** 2;
    b += changed[i] * (x[i] - original[i]);
    c += original[i] * (2 * x[i] - original[i]);
  }
  if (!(a > 1e-12 && c > 0)) return;
  const gain = (Math.sqrt(b * b + a * c) - b) / a;
  if (!(gain >= .5 && gain <= 1.5)) return;
  for (let i = 0; i < x.length; i++) {
    changed[i] = x[i] - original[i] + gain * changed[i];
    if (Math.abs(changed[i]) > 1) return;
  }
  x.set(changed);
}

export function applyDispersion(pcm, cycles, phones, config) {
  const { first, last, radians, smooth } = config;
  if (pcm.length !== cycles.length) throw Error("Expected a phase for each tone sample");
  if (!Number.isInteger(first) || !Number.isInteger(last) || first < 2 || first > last || last > 12 ||
      !(radians >= 0 && radians <= Math.PI / 2) || (!smooth && !Number.isInteger(config.seed)))
    throw Error("Invalid harmonic phase controls");
  if (!radians) return pcm;
  for (const [i, p] of phones.entries()) {
    if (!p.group?.speech || !(p.symbol in vowel) || p.symbol === "ɜ" || p.nasal) continue;
    const start = Math.max(0, Math.ceil((p.start + .015) * rate));
    const end = Math.min(pcm.length, Math.floor((p.end - .015) * rate));
    if (end - start < 2) continue;
    disperse(pcm.subarray(start, end), cycles.subarray(start, end), config, config.seed ^ i);
  }
  return pcm;
}
