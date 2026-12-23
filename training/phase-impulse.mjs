// Generate a 5 ms F0 and voicing track from the score and predicted spectra.
// The phase clock pauses during unvoiced intervals. No reference audio or
// pitch analysis enters the renderer.
import { rate } from "../singer.mjs";
import { color } from "../quality.mjs";
import { SpectralStream } from "../trajectory.mjs";
import { distribute } from "./phase-filter.mjs";

export const impulses = {
  i0: { gate: "phone", depth: 0, air: 1, smooth: 0.54 },
  i1: { gate: "sonorant", depth: 0, air: 1, smooth: 0.54 },
  i2: { gate: "energy", depth: 0, air: 1, smooth: 0.54 },
  i3: { gate: "energy", depth: 0.8, air: 1, smooth: 0.54 },
  i4: { gate: "phone", depth: 0.8, air: 0.5, smooth: 0.36 },
  i5: { gate: "energy", depth: 0.4, air: 1.8, smooth: 0.67 },
};

const step = 0.005;
const spacing = rate * step;
function voiced(phone, row, gate) {
  if (!phone?.voice || !row) return false;
  if (gate === "phone") return true;
  if (gate === "sonorant") return phone.voice >= 0.5;
  // Compare a low partial with the strongest frication band. Require
  // stronger evidence for fricatives and closures than for sonorants.
  let low = -120, high = -120;
  for (let j = 2; j <= 8; j++) low = Math.max(low, row[j]);
  for (let j = 23; j < 40; j++) high = Math.max(high, row[j]);
  return phone.voice >= 0.5 ? low > -55 && low > high - 5 : low > -46 && low > high + 5;
}

function excite(samples, clock, seed, cfg) {
  let phase = 0, delayed = 0, smooth = 0, dc = 0, prior = 0, parity = 1;
  for (let i = 0; i < samples.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    const x = seed / 2147483648;
    const position = i / rate / step;
    const j = Math.floor(position), u = position - j;
    const left = clock[j], right = clock[j + 1] ?? left;
    const a = left.hz, b = clock[j + 1]?.hz ?? 0;
    const amount = (a ? 1 - u : 0) + (b ? u : 0);
    const f = a && b ? a + (b - a) * u : a || b;
    let impulse = delayed;
    delayed = 0;
    phase += f / rate;
    if (phase >= 1) {
      phase--;
      // Carry the fractional delay and the same pulse gain into the
      // following sample, even when it lies across a frame boundary.
      const depth = 0.6 * (left.roughness + u * (right.roughness - left.roughness));
      const gain = (1 + parity * depth) / Math.sqrt(1 + depth * depth);
      parity = -parity;
      const fraction = phase * rate / f;
      impulse += gain * fraction;
      delayed = gain * (1 - fraction);
    }
    smooth = cfg.smooth * smooth + (1 - cfg.smooth) * impulse;
    dc += 0.015 * (smooth - dc);
    const breath = left.breath + u * (right.breath - left.breath);
    const air = cfg.air * breath / 0.24;
    const buzz = -(smooth - dc) + air * (0.002 * x + 0.008 * (x - prior));
    samples[i] = 0.1 * x + amount * (buzz - 0.1 * x);
    prior = x;
  }
}

export function impulse(source, inputs, rows, cfg) {
  if (source.position || rows.length !== inputs.length ||
      rows.length !== Math.ceil(source.frames / 240))
    throw Error("Expected a fresh Singer and matching 10 ms frames");
  const seed = source.rng;
  const clock = [], targets = [];
  const shape = color(source);
  const original = source.excite;
  const block = new Float32Array(240);
  source.excite = function () {
    if (this.position % spacing === 0) {
      const i = Math.floor(this.position / 240);
      const p = this.score.phones[this.pi];
      const active = this.position / rate >= p.start && this.position / rate < p.end;
      const on = active && inputs[i] && voiced(p, rows[i], cfg.gate);
      const { roughness, breath } = this.current;
      clock.push({ hz: on ? this.inc * rate : 0, roughness, breath });
    }
    return 0;
  };
  try {
    for (const [i, row] of rows.entries()) {
      source.read(block);
      const hz = clock[2 * i].hz;
      const target = inputs[i] ? shape(Float32Array.from(row), 240 * i) : row;
      targets.push(hz ? distribute(target, hz, cfg.depth) : target);
    }
  } finally {
    source.excite = original;
  }
  const frames = source.frames;
  const samples = new Float32Array(frames);
  excite(samples, clock, seed, cfg);
  // Feed the carrier directly, before any waveform saturation or dry mix.
  let position = 0;
  const carrier = {
    frames,
    read(out) {
      const part = samples.subarray(position, position + out.length);
      out.set(part);
      position += part.length;
      return part.length;
    },
  };
  const stream = new SpectralStream(carrier, targets.values(), null, true);
  const pcm = new Float32Array(frames);
  stream.read(pcm);
  return pcm;
}
