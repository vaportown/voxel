// Frame controls use only v4 phone features and the adapted prediction.
function linear({ w, b }, x) {
  return Float64Array.from(b, (bias, i) => {
    const row = w[i];
    for (let j = 0; j < row.length; j++) bias += x[j] * row[j];
    return bias;
  });
}

const db = (p) => 10 * Math.log10(Math.max(1e-12, p));
const bound = (x) => Math.max(-110, Math.min(0, x));
function spectrum(power, matrix) {
  const result = new Float64Array(40);
  for (let i = 0; i < matrix.length; i++)
    for (let j = 0; j < 40; j++) result[j] += power[i] * matrix[i][j];
  return result.map(db);
}

export function compensate(row, leakage, { steps, amount }) {
  const trial = Float64Array.from(row);
  for (let pass = 0; pass < steps; pass++) {
    const measured = spectrum(trial.map((x) => 10 ** (x / 10)), leakage);
    for (let j = 0; j < 40; j++)
      trial[j] = row[j] + Math.min(6, Math.max(-6, trial[j] - measured[j]));
  }
  for (let j = 0; j < 40; j++) row[j] = bound(row[j] + amount * (trial[j] - row[j]));
}

function controller(model, config) {
  const { layers: [hidden, output, correct], basis, harmonics } = model;
  const anchor = basis.map((row) => row.indexOf(Math.max(...row)));
  return (row, x) => {
    const cues = new Float64Array(60);
    for (let j = 0; j < 40; j++) cues[j] = (row[j] + 60) / 20;
    cues.set(x.subarray(312, 332), 40);
    const h = linear(hidden, cues).map((v) => v / (1 + Math.exp(-v)));
    const gains = linear(output, h).map((v, i) => {
      const k = anchor[i];
      const offset = row[k] - db(basis[i][k]);
      return Math.max(-100, Math.min(-14, offset - 5 + 19 * Math.tanh(v)));
    });
    if (config.family === "differentiable") {
      const measured = spectrum(gains.map((v) => 10 ** (v / 10)), basis);
      for (let j = 0; j < 40; j++) cues[j] = (measured[j] - row[j]) / 20;
      const delta = linear(correct, cues);
      for (let j = 0; j < 40; j++)
        row[j] = bound(row[j] + config.amount * 8 * Math.tanh(delta[j]));
    }
    return gains.map((v, i) =>
      10 ** ((v + (i < harmonics ? (config.harmonicDb ?? 0) : 0)) / 20));
  };
}

export function shapeSource(source, rows, features, model, config) {
  if (features.length !== rows.length) throw Error("Mismatched source frames.");
  if (config.family === "spectrum") {
    for (const [i, row] of rows.entries())
      if (features[i]) compensate(row, model.leakage, config);
    return;
  }
  const predict = controller(model, config);
  const gains = rows.map((row, i) => features[i] ? predict(row, features[i]) : null);
  if (!config.mix) return;
  const { harmonics, filters } = model;
  const zero = new Float64Array(harmonics + filters.length);
  const noise = filters.map(([gain, b, c], i) => ({
    gain, b, c, last: 0, previous: 0,
    state: source.rng ^ Math.imul(0x9e3779b9, i + 1),
  }));
  // Rotate each harmonic once per setting. Keep the Singer's phase and
  // random sequence intact so a source change cannot move the pitch.
  const phase = Float64Array.from({ length: harmonics }, (_, i) =>
    config.phase ? -Math.PI * i * (i + 1) / harmonics : 0);
  const cos = phase.map(Math.cos), sin = phase.map(Math.sin);
  const excite = source.excite;
  source.excite = function (output, pulse, air, flow) {
    const original = excite.call(this, output, pulse, air, flow);
    const index = Math.floor(this.position / 240);
    const u = (this.position - 240 * index) / 240;
    const a = gains[index], b = gains[index + 1];
    if (!a && !b) {
      for (const n of noise) n.last = n.previous = 0;
      return original;
    }
    const left = a ?? zero, right = b ?? zero;
    const angle = 2 * Math.PI * this.phase;
    const dx = Math.cos(angle), dy = Math.sin(angle);
    let x = dx, y = dy, value = 0;
    for (let i = 0; i < harmonics; i++) {
      const level = left[i] + u * (right[i] - left[i]);
      value += level * (y * cos[i] + x * sin[i]);
      const nx = dx * x - dy * y;
      y = dy * x + dx * y;
      x = nx;
    }
    for (let j = 0; j < noise.length; j++) {
      const n = noise[j], i = j + harmonics;
      n.state = (Math.imul(1664525, n.state) + 1013904223) | 0;
      const white = n.state * (Math.sqrt(3) / 2147483648);
      const sample = n.gain * white + n.b * n.last - n.c * n.previous;
      n.previous = n.last;
      n.last = sample;
      value += sample * (left[i] + u * (right[i] - left[i]));
    }
    const active = (a ? 1 - u : 0) + (b ? u : 0);
    return original * (1 - config.mix * active) + config.mix * value;
  };
}
