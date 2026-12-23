// Apply the residual before color and spectral transfer. Read all neighbor
// values from the original projection, including the left side of each window.
const networks = new WeakMap();

function parameters(model) {
  if (!networks.has(model)) {
    const layers = model.layers.map(({ w, b }, i) => {
      if (b.length !== (i ? 80 : 48) || w.length !== b.length * (i ? 48 : 184) ||
          !w.every(Number.isFinite) || !b.every(Number.isFinite))
        throw Error("Invalid residual layer.");
      return { w: Float32Array.from(w), b: Float32Array.from(b) };
    });
    if (layers.length !== 2) throw Error("Expected two residual layers.");
    networks.set(model, layers);
  }
  return networks.get(model);
}

function affine(x, { w, b }, output, activate) {
  let k = 0;
  for (let j = 0; j < output.length; j++) {
    let value = b[j];
    for (let i = 0; i < x.length; i++) value += x[i] * w[k++];
    output[j] = activate ? value / (1 + Math.exp(-value)) : value;
  }
}

export function correct(rows, features, model, config) {
  const { lag, bias, gain, mix, tilt } = config;
  if (rows.length !== features.length || !Number.isInteger(lag) || lag < 1 || lag > 6 ||
      ![bias, gain, mix, tilt].every(Number.isFinite))
    throw Error("Invalid residual inputs.");
  const [first, last] = parameters(model);
  const original = rows.map((row, i) => {
    if (features[i] === null) return null;
    if (features[i]?.length !== 376 || row.length !== 40)
      throw Error("Expected 376 features and 40 bands.");
    return Float32Array.from(row, (value) => (value + 60) / 20);
  });
  const x = new Float32Array(184);
  const hidden = new Float32Array(48);
  const out = new Float32Array(80);
  for (let i = 0; i < rows.length; i++) {
    const center = original[i];
    if (!center) continue;
    let left = i, right = i;
    while (left > i - lag && original[left - 1]) left--;
    while (right < i + lag && original[right + 1]) right++;
    x.set(center);
    x.set(features[i].subarray(312), 40);
    for (let j = 0; j < 40; j++) {
      x[104 + j] = (original[left][j] - center[j]) * (1 - bias);
      x[144 + j] = (original[right][j] - center[j]) * (1 + bias);
    }
    affine(x, first, hidden, true);
    affine(hidden, last, out, false);
    for (let j = 0; j < 40; j++) {
      const change = out[j] + mix * (out[40 + j] - out[j]);
      const db = 20 * change * gain * (1 + tilt * (2 * j / 39 - 1));
      const value = rows[i][j] + Math.max(-12, Math.min(12, db));
      rows[i][j] = Math.max(-110, Math.min(0, value));
    }
  }
  return rows;
}
