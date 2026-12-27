// The central spectrum and both sides of each difference come from w12.
export const wide = {
  n0: { gain: 0.6, correction: 0 },
  n1: { gain: 1, correction: 0 },
  n2: { gain: 1.4, correction: 0 },
  n3: { gain: 1, correction: 0.5 },
  n4: { gain: 0.6, correction: 1 },
  n5: { gain: 1, correction: 1 },
};

export function predictWide(model) {
  return prepareWide(model)();
}

// Compile the coefficients once. Each predictor owns its activations and sums.
export function prepareWide({ layers, lags }) {
  if (lags.join() !== "2,6,12" || layers.length !== 3) throw Error("Invalid context model");
  const widths = [656, 128, 96, 40];
  const packed = layers.map((layer, k) => packLayer(layer, widths[k], widths[k+1]));
  const steps = [...lags];
  return () => predictor(packed, widths, steps);
}

function predictor(packed, widths, lags) {
  const project = packed.map(wideLayer);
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
        const sums = project[k](buffers[k]), output = buffers[k+1];
        for (let a = 0; a < output.length; a++) {
          const v = sums[a];
          output[a] = k === 2 ? v : v / (1 + Math.exp(-v));
        }
      }
      return row.map((v, j) => Math.max(-110, Math.min(0, v + 20 * gain * buffers[3][j])));
    });
  };
}

function packLayer({ w, b }, inputs, outputs) {
  if (outputs % 8 || b.length !== outputs || w.length !== inputs * outputs ||
      !w.every(Number.isFinite) || !b.every(Number.isFinite)) throw Error("Invalid context weights");
  // Lay out eight output rows together so one input serves eight consecutive weights.
  const weights = new Float32Array(w.length), bias = Float32Array.from(b);
  for (let i = 0, p = 0; i < outputs; i += 8)
    for (let j = 0; j < inputs; j++)
      for (let r = i; r < i + 8; r++) weights[p++] = w[r * inputs + j];

  return { weights, bias, inputs, outputs };
}

function wideLayer({ weights, bias, inputs, outputs }) {
  // Keep each dot product in input order and round only after activation.
  const sums = new Float64Array(outputs);
  return input => {
    for (let i = 0, p = 0; i < outputs; i += 8) {
      let a = bias[i], b = bias[i+1], c = bias[i+2], d = bias[i+3];
      let e = bias[i+4], f = bias[i+5], g = bias[i+6], h = bias[i+7];
      for (let j = 0; j < inputs; j++) {
        const x = input[j];
        a += weights[p++] * x;
        b += weights[p++] * x;
        c += weights[p++] * x;
        d += weights[p++] * x;
        e += weights[p++] * x;
        f += weights[p++] * x;
        g += weights[p++] * x;
        h += weights[p++] * x;
      }
      sums[i] = a; sums[i+1] = b; sums[i+2] = c; sums[i+3] = d;
      sums[i+4] = e; sums[i+5] = f; sums[i+6] = g; sums[i+7] = h;
    }
    return sums;
  };
}
