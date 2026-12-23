// The phone map sees only the current spectrum and the 40 ms difference.
// At playback the score supplies the desired class. Take one bounded step
// along its log probability, then restore each frame's original power.
import { match } from "./shape-contrast.mjs";

export const guidance = {
  ph0: { step: 24, pitch: "rp2", vowels: false },
  ph1: { step: 56, pitch: "rp2", vowels: false },
  ph2: { step: 24, pitch: "rp2", vowels: true },
  ph3: { step: 56, pitch: "rp2", vowels: true },
  ph4: { step: 24, pitch: "rp2", vowels: true, unvoiced: 1 },
};

export function logits({ weights, bias }, here, before, after) {
  return weights.map((w, index) => {
    let value = bias[index];
    for (let j = 0; j < 40; j++)
      value += w[j] * here[j] + .5 * w[40 + j] * (after[j] - before[j]);
    return value;
  });
}

export function gradient(inputs, rows, model, vowels) {
  const { classes, weights } = model;
  const result = rows.map(() => new Float64Array(40));
  for (let i = 0; i < rows.length; i++) {
    if (!inputs[i]) continue;
    const label = inputs[i].indexOf(2, 80) - 80;
    if (label <= 0 || label >= 40) throw Error("Expected a central phone");
    if (!vowels && label <= 16) continue;
    const target = classes.indexOf(label);
    if (target < 0) continue;
    let lo = i, hi = i;
    for (let k = 0; k < 2; k++) {
      if (inputs[lo - 1]) lo--;
      if (inputs[hi + 1]) hi++;
    }
    const score = logits(model, rows[i], rows[lo], rows[hi]);
    const max = Math.max(...score);
    const exp = score.map(s => Math.exp(s - max));
    const sum = exp.reduce((a, b) => a + b);
    for (const [k, w] of weights.entries()) {
      const residual = Number(target === k) - exp[k] / sum;
      for (let j = 0; j < 40; j++) {
        result[i][j] += residual * w[j];
        result[lo][j] -= .5 * residual * w[40 + j];
        result[hi][j] += .5 * residual * w[40 + j];
      }
    }
  }
  return result;
}

export function guide(inputs, rows, model, { step, vowels }) {
  const delta = gradient(inputs, rows, model, vowels);
  return rows.map((row, i) => {
    if (!inputs[i] || !delta[i].some(Boolean)) return row;
    const next = delta[i].map((value, k) => row[k] + 4 * Math.tanh(value * step / 4));
    return match(row, next, 4);
  });
}
