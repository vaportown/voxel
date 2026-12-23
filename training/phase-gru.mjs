// The first 80 elements of each joint row hold the local spectral encoding.
// Each direction of the GRU writes its 48 state values in a separate slice.
const encoded = 80, hidden = 48, joint = encoded + 2 * hidden;
const sigmoid = v => 1 / (1 + Math.exp(-v));

function affine({ w, b }, width, height) {
  if (w.length !== width * height || b.length !== height ||
      !w.every(Number.isFinite) || !b.every(Number.isFinite)) throw Error("Invalid recurrent weights");
  const weights = Float32Array.from(w), bias = Float32Array.from(b);
  return (x, dest, activate = false) => {
    let at = 0;
    for (let i = 0; i < height; i++) {
      let v = bias[i];
      for (let j = 0; j < width; j++) v += weights[at++] * x[j];
      dest[i] = activate ? v * sigmoid(v) : v;
    }
  };
}

function scan(rows, direction, input, recurrent) {
  const state = new Float32Array(hidden);
  const a = new Float32Array(3 * hidden), b = new Float32Array(3 * hidden);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[direction ? rows.length - i - 1 : i];
    if (!row) {
      state.fill(0);
      continue;
    }
    input(row, a);
    recurrent(state, b);
    // PyTorch gate order is reset, update, new. The reset gate scales the
    // recurrent bias along with the contribution from the preceding state.
    for (let j = 0; j < hidden; j++) {
      const reset = sigmoid(a[j] + b[j]);
      const update = sigmoid(a[hidden + j] + b[hidden + j]);
      const candidate = Math.tanh(a[2 * hidden + j] + reset * b[2 * hidden + j]);
      state[j] = candidate + update * (state[j] - candidate);
    }
    row.set(state, encoded + direction * hidden);
  }
}

export function predictRecurrent({ layers, lags, gates }) {
  if (lags.join() !== "2,6,12" || layers.length !== 3 || gates.length !== 4)
    throw Error("Invalid recurrent model");
  const encode = affine(layers[0], 656, encoded);
  const head = affine(layers[1], joint, 80), output = affine(layers[2], 80, 40);
  const memory = gates.map((g, i) => affine(g, i % 2 ? hidden : encoded, 3 * hidden));
  return (inputs, previous, gain) => {
    if (!Number.isFinite(gain) || inputs.length !== previous.length)
      throw Error("Mismatched recurrent frames");
    const base = previous.map((row, i) => inputs[i] && row.map(v => (v + 60) / 20));
    const x = new Float32Array(656);
    const rows = inputs.map((features, i) => {
      if (!features) return null;
      x.set(features);
      x.set(base[i], 376);
      let at = 416;
      for (const lag of lags) {
        for (const step of [-1, 1]) {
          let j = i;
          while (Math.abs(i - j) < lag && base[j + step]) j += step;
          for (let k = 0; k < 40; k++) x[at++] = base[j][k] - base[i][k];
        }
      }
      const row = new Float32Array(joint);
      encode(x, row, true);
      return row;
    });
    scan(rows, 0, memory[0], memory[1]);
    scan(rows, 1, memory[2], memory[3]);
    const h = new Float32Array(80), delta = new Float32Array(40);
    return previous.map((row, i) => {
      if (!rows[i]) return row;
      head(rows[i], h, true);
      output(h, delta);
      return row.map((v, k) => Math.max(-110, Math.min(0, v + 20 * gain * delta[k])));
    });
  };
}
