// The central spectrum and both sides of each difference come from w12.
export const wide = {
  n0: { gain: 0.6, correction: 0 },
  n1: { gain: 1, correction: 0 },
  n2: { gain: 1.4, correction: 0 },
  n3: { gain: 1, correction: 0.5 },
  n4: { gain: 0.6, correction: 1 },
  n5: { gain: 1, correction: 1 },
};

export function predictWide({ layers, lags }) {
  if (lags.join() !== "2,6,12" || layers.length !== 3) throw Error("Invalid context model");
  const widths = [656, 128, 96, 40];
  const params = layers.map(({ w, b }, k) => {
    if (b.length !== widths[k+1] || w.length !== b.length * widths[k] ||
        !w.every(Number.isFinite) || !b.every(Number.isFinite)) throw Error("Invalid context weights");
    return { weights: Float32Array.from(w), bias: Float32Array.from(b) };
  });
  const buffers = widths.map(n => new Float32Array(n));
  return (features, spectra, gain) => {
    if (!Number.isFinite(gain) || spectra.length !== features.length)
      throw Error("Mismatched context frames");
    const base = spectra.map((row, i) => features[i] && row.map(v => (v + 60) / 20));
    return spectra.map((row, i) => {
      if (!features[i]) return row;
      const x = buffers[0];
      x.set(features[i]);
      x.set(base[i], 376);
      let at = 416;
      for (const lag of lags) {
        for (const step of [-1, 1]) {
          let j = i;
          while (Math.abs(i - j) < lag && base[j + step]) j += step;
          for (let k = 0; k < 40; k++) x[at++] = base[j][k] - base[i][k];
        }
      }
      for (let k = 0; k < 3; k++) {
        const { weights, bias } = params[k];
        const input = buffers[k], output = buffers[k+1];
        let offset = 0;
        for (let a = 0; a < output.length; a++) {
          let v = bias[a];
          for (let b = 0; b < input.length; b++) v += weights[offset++] * input[b];
          output[a] = k === 2 ? v : v / (1 + Math.exp(-v));
        }
      }
      return row.map((v, j) => Math.max(-110, Math.min(0, v + 20 * gain * buffers[3][j])));
    });
  };
}
