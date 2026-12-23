// Use the programmed pitch to redistribute low-band power before projection.
// The acoustic model sees the same phone features at every requested pitch.
import { rate } from "../singer.mjs";
import { vowel } from "../plan.mjs";
import { color } from "../quality.mjs";
import { gestureMix } from "../contour.mjs";
import { SpectralStream } from "../trajectory.mjs";

export const filters = {
  f0: { project: false, depth: 0 },
  f1: { project: true, depth: 0.5 },
  f2: { project: true, depth: 1 },
  f3: { project: false, depth: 1 },
  f4: { project: true, depth: 0, amount: 0 },
  f5: { project: false, depth: 1, amount: 0 },
};

const mel = Math.log1p(10000 / 700) / 39;
const hz = Float64Array.from({length: 40}, (_, j) => 700 * Math.expm1(j * mel));
// Convert mean bin power to energy and back. Group each band with its
// closest harmonic. Preserve the total power in each group, including F0.
export function distribute(row, fundamental, amount) {
  if (!amount) return row;
  if (!(fundamental > 0 && Number.isFinite(fundamental))) throw Error("Invalid fundamental");
  const power = new Float64Array(40);
  const weights = new Float64Array(40);
  const result = row.slice();
  for (let i = 0; hz[i] < 1400; i++) {
    const k = Math.max(1, Math.round(hz[i] / fundamental));
    const bandwidth = (hz[i] + 700) * (i ? 1 : 0.5);
    const width = Math.hypot(24, 0.45 * mel * bandwidth);
    weights[i] = bandwidth * Math.exp(-0.5 * ((hz[i] - fundamental * k) / width) ** 2);
    power[i] = bandwidth * 10 ** (row[i] / 10);
  }
  for (let start = 0; hz[start] < 1400;) {
    const k = Math.max(1, Math.round(hz[start] / fundamental));
    let end = start, total = 0, scale = 0;
    while (hz[end] < 1400 && Math.max(1, Math.round(hz[end] / fundamental)) === k) {
      total += power[end];
      scale += weights[end++];
    }
    const mix = amount * Math.min(1, Math.max(0, (1400 - k * fundamental) / 600));
    for (let j = start; j < end; j++) {
      const ratio = scale > 0 ? total * weights[j] / (scale * power[j]) : 1;
      result[j] = Math.max(-110, Math.min(0, row[j] + 10 * Math.log10(1 + mix * (ratio - 1))));
    }
    start = end;
  }
  return result;
}

export function filtered(source, inputs, rows, config) {
  const shape = color(source);
  const original = source.excite;
  const clock = [];
  source.excite = function (...args) {
    const p = this.score.phones[this.pi];
    if (this.position % 240 === 0 && p?.symbol in vowel)
      clock[this.position / 240] = this.inc * rate;
    return original.call(this, ...args);
  };
  function* targets() {
    for (const [i, row] of rows.entries()) {
      if (!inputs[i]) yield row;
      else {
        const target = shape(row, i * 240);
        yield clock[i] ? distribute(target, clock[i], config.depth) : target;
      }
    }
  }
  const stream = new SpectralStream(source, targets(), gestureMix(source.score.phones), config.project);
  const pcm = new Float32Array(stream.frames);
  stream.read(pcm);
  return pcm;
}
