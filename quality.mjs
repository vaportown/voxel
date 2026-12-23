// Shape the prediction on the same control clock as the physical source.
// The voiced contribution fades at phone boundaries. Frication, bursts,
// and silence retain their own targets.
import { vowel } from "./plan.mjs";
import { presets, rate } from "./singer.mjs";

const neutral = presets.lyric;
const step = Math.log1p(10000 / 700) / 39;
const centers = Float64Array.from(
  { length: 40 },
  (_, i) => 700 * Math.expm1(i * step),
);
const tilt = centers.map((f) => Math.log2((500 + f) / 1000));
const voiced = (p) =>
  p.symbol in vowel || p.syllabic || "mnŋɹlwj".includes(p.symbol);

function sonority(phones) {
  let cursor = 0;
  return (t) => {
    const radius = 0.015;
    while (cursor < phones.length && phones[cursor].end <= t - radius) cursor++;
    let amount = 0;
    for (
      let i = cursor;
      i < phones.length && phones[i].start < t + radius;
      i++
    ) {
      const p = phones[i];
      if (!voiced(p)) continue;
      const span = Math.min(t + radius, p.end) - Math.max(t - radius, p.start);
      amount += span / (2 * radius);
    }
    return Math.min(1, amount);
  };
}

// The original tract and the learned envelope both impose resonances.
// A glottal carrier can instead let the filter supply the resonances once.
// Match the gain and jitter of the source, leaving consonant noise intact.
export function excitation(pulseMix) {
  let previous = 0;
  return function (output, pulse, air, flow) {
    const amount = Math.max(
      0,
      (this.current.breath - neutral.breath) / (1 - neutral.breath),
    );
    const last = previous;
    previous = air;
    if (!pulseMix && !amount) return output;
    const aspiration = (air - 0.65 * last) * amount * amount * (0.6 + flow);
    const p = this.score.phones[this.pi];
    if (this.gain === 0 || !voiced(p)) return output;
    const edge = Math.min(
      this.position / rate - p.start,
      p.end - this.position / rate,
    );
    const weight = Math.max(0, Math.min(1, edge / 0.006));
    const residual =
      this.gain *
      this.drive *
      ((1 - this.air) * (1 + this.variation) * pulse +
        this.air * air * (0.17 + 0.46 * flow));
    return (
      output +
      weight * (pulseMix * (residual - output) + this.gain * aspiration)
    );
  };
}

export function color(source) {
  const strength = sonority(source.score.phones);
  const scratch = new Float32Array(40);
  return (bands, center, secondary) => {
    const v = source.controlsAt(center);
    if (!v) throw Error("Missing voice controls at the envelope center");
    const weight = strength(center / rate);
    if (!weight) return bands;
    // A second frozen estimate contributes only in voiced frames.
    if (secondary) {
      const mix = 0.45 * weight;
      for (let i = 0; i < 40; i++) bands[i] += mix * (secondary[i] - bands[i]);
    }
    const ratio = 1 + weight * (v.scale / neutral.scale - 1);
    const effort = weight * (v.effort - neutral.effort);
    if (ratio === 1 && effort === 0) return bands;
    scratch.set(bands);
    for (let i = 0; i < bands.length; i++) {
      // A tract length change moves the envelope along the frequency axis.
      // Leave the fundamental region and high-frequency noise anchored.
      const hz = centers[i];
      const warp = Math.max(
        0,
        Math.min(1, (hz - 220) / 340, (7800 - hz) / 3400),
      );
      const bin = Math.min(
        39,
        Math.log1p(hz / (700 * (1 + (ratio - 1) * warp))) / step,
      );
      const lo = Math.min(38, Math.floor(bin));
      const level = scratch[lo] + (bin - lo) * (scratch[lo + 1] - scratch[lo]);
      // Effort changes the slope of the glottal spectrum about 500 Hz.
      const pressure = effort * (3 + 4.8 * tilt[i]);
      bands[i] = Math.min(0, Math.max(-110, level + pressure));
    }
    return bands;
  };
}
