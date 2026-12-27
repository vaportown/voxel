// Whole-utterance speech from an explicitly supplied acoustic model.
// Both use the same 10 ms targets, oscillator, and two three-pass projections.
import { Singer, rate } from "./singer.mjs";
import { frames, predictor, gestureMix } from "./contour.mjs";
import { vowel } from "./plan.mjs";
import { color, excitation } from "./quality.mjs";
import { accent, contrast, controller, correctBroad, predictWide } from "./cpu/acoustic.mjs";
import { align, distribute, maskedCarriers, project, splitPower } from "./cpu/waveform.mjs";
import { caps, decompose, mix, nodes, stages, width } from "./cpu/field.mjs";

function unpack(packed) {
  if (typeof packed !== "string") throw Error("Expected packed CPU speech weights");
  const bytes = Uint8Array.from(atob(packed), c => c.charCodeAt(0));
  if (bytes.length % 4) throw Error("Invalid CPU speech model size");
  const view = new DataView(bytes.buffer);
  let data = new Float32Array(bytes.length / 4);
  for (let i = 0; i < data.length; i++) {
    data[i] = view.getFloat32(i * 4, true);
    if (!Number.isFinite(data[i])) throw Error("Invalid CPU speech weight");
  }
  let offset = 0;
  function vector(n) {
    const start = offset;
    offset += n;
    return data.subarray(start, offset);
  }
  const matrix = (rows, columns) => Array.from({ length: rows }, () => vector(columns));
  function wide() {
    const widths = [656, 128, 96, 40];
    const layers = widths.slice(1).map((n, i) => ({ w: vector(n * widths[i]), b: vector(n) }));
    return predictWide({ layers, lags: [2, 6, 12] });
  }
  const dynamic = wide(), broad = wide();
  // Controller views only need the tail. Release the two unpacked networks.
  data = data.slice(offset);
  offset = 0;
  const layers = [[32, 60], [17, 32], [40, 60]].map(([m, n]) => ({
    w: matrix(m, n), b: vector(m),
  }));
  const model = { layers, basis: matrix(17, 40), harmonics: 12 };
  if (offset !== data.length) throw Error("Invalid CPU speech model size");
  const adjust = controller(model, { family: "differentiable", amount: 1.5 });
  return { dynamic, broad, adjust };
}

function spectra(source, inputs, { prior, dynamic, broad, adjust }) {
  const base = inputs.map(prior);
  function predict(net) {
    const rows = net(inputs, base, 1);
    for (const [i, row] of rows.entries()) if (inputs[i]) adjust(row, inputs[i]);
    if (net === dynamic)
      accent(source, inputs, rows, { center: true, expand: 1.65, edge: 1.3 });
    return contrast(inputs, rows, { band: .35, motion: .70 });
  }
  return correctBroad(predict(dynamic), predict(broad), inputs, { fraction: .5 });
}

function synthesize(source, inputs, rows) {
  const { frames, score } = source;
  const seed = (source.rng ^ 0x9e3779b9) | 0;
  const shape = color(source), gestures = gestureMix(score.phones);
  const physical = new Float32Array(frames), dry = gestures && new Float32Array(frames);
  const noise = new Float32Array(frames), gate = new Float32Array(frames);
  const cycles = new Float64Array(frames);
  const phone = [], toneTargets = [], noiseTargets = [];
  const excite = excitation(0);
  let wraps = 0, previous = 0, hz = 0;
  // Observe the same samples and oscillator clock as the physical voice.
  // sm2 uses the phone boundary for its gate even within a diphthong.
  source.excite = function (sample, pulse, white, flow) {
    const i = this.position;
    if (this.phase < previous) wraps++;
    previous = this.phase;
    cycles[i] = wraps + previous;
    noise[i] = white * (0.06 + 0.06 * flow);
    const p = score.phones[this.pi];
    const voiced = p.symbol in vowel;
    if (i % 120 === 0)
      phone.push(i / rate < p.start || i / rate >= p.end || p.voice ? 1 : 0);
    if (i % 240 === 0) hz = voiced ? this.inc * rate : 0;
    if (voiced) {
      const edge = Math.min(i / rate - p.start, p.end - i / rate);
      const u = Math.min(1, Math.max(0, (edge - .015) / .015));
      gate[i] = u * u * (3 - 2 * u);
    }
    return excite.call(this, sample, pulse, white, flow);
  };
  for (const [i, row] of rows.entries()) {
    const start = i * 240;
    source.readPair(physical.subarray(start, start + 240), dry?.subarray(start, start + 240));
    if (!inputs[i]) {
      toneTargets.push(row);
      noiseTargets.push(new Float32Array(40).fill(-120));
      continue;
    }
    const { breath, roughness } = source.controlsAt(start);
    const target = distribute(shape(row.slice(), start), hz, hz ? 1 : 0);
    for (let k = start; k < Math.min(start + 240, frames); k++) gate[k] *= 1 - roughness;
    const [tone, air] = splitPower(target, gate[start], breath, 6800);
    toneTargets.push(tone);
    noiseTargets.push(air);
  }
  const { phoneNoise } = maskedCarriers(physical, { phone, measured: phone }, score.phones, seed);
  const pcm = project(phoneNoise, toneTargets), aspiration = project(noise, noiseTargets);
  align(pcm, cycles, gate);
  for (let i = 0; i < frames; i++) {
    let wet = pcm[i] + aspiration[i];
    if (Math.abs(wet) > .9)
      wet = Math.sign(wet) * (.9 + .1 * Math.tanh((Math.abs(wet) - .9) * 10));
    pcm[i] = gestures ? dry[i] + gestures(i) * (wet - dry[i]) : wet;
  }
  return pcm;
}

// Keep the seven corrections at the precision used by the joint fit.
// Limit scratch space to one block. The FIR reads the full input on
// both sides of a block boundary, including the adjacent 36 samples.
function filter(pcm, score, joint) {
  const bands = new Float32Array(width * pcm.length);
  for (let start = 0; start < pcm.length; start += 4096) {
    const end = Math.min(pcm.length, start + 4096);
    const block = decompose(pcm, start, end);
    for (let i = start; i < end; i++)
      for (let j = 0; j < width; j++) bands[i * width + j] = block[j][i - start];
  }
  return mix(pcm, bands, nodes(score), joint, 1);
}

// Return mono 24 kHz Float32 PCM. The optional joint filter changes only
// the source levels in seven bands, on the original speech clock.
export function createSpeechRenderer({ prior, packed, joint }) {
  if (prior?.version !== 4) throw Error("Expected a version 4 speech model");
  if (!Array.isArray(joint) || joint.length !== caps.length * stages.length)
    throw Error("Invalid speech gains");
  const gains = Array.from(joint, (row, i) => {
    const cap = caps[Math.floor(i / stages.length)];
    if (!Array.isArray(row) || row.length !== width) throw Error("Invalid speech gains");
    const values = Array.from(row);
    if (!values.every(v => Number.isFinite(v) && Math.abs(v) <= cap))
      throw Error("Invalid speech gains");
    return values;
  });
  const model = { prior: predictor(prior), ...unpack(packed) };
  return function renderSpeech(line, voice = {}, preset = "sm2") {
    if (preset !== "sm2" && preset !== "fd1") throw Error("Choose sm2 or fd1 for CPU speech.");
    const source = new Singer(line, voice);
    if (!source.spoken) throw Error("CPU speech requires a speech score.");
    if (source.frames > 30 * rate) throw Error("Split CPU speech into clips of at most 30 seconds.");
    const { score } = source;
    const inputs = [...frames(line, Math.ceil(source.frames / 240), score.lead, score, 4)];
    const pcm = synthesize(source, inputs, spectra(source, inputs, model));
    const result = preset === "fd1" ? filter(pcm, score, gains) : pcm;
    if (!result.every(x => Math.abs(x) <= 1)) throw Error("Invalid speech sample");
    return result;
  };
}
