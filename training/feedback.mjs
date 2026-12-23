// A shared /p/ filter. The five rows control late closure, early and late
// release, and the first and last part of the adjacent vowel edge. Keep
// frequencies above the recognizer's Nyquist frequency at unity gain.
import { events } from "./vot.mjs";
import { prepareStop, renderStop } from "./stop-wave.mjs";

export const feedback = {
  fb1: { fit: "contrast", amount: 1 },
  fb0: { fit: "target", amount: 1 },
  fb2: { fit: "contrast", amount: .5 },
};
export const limits = [3, 8, 8, 3, 2];
export const width = 7;
const row = [-1,-1,0,1,1,2,2,3,3,4];

export function validate(model) {
  if (model?.version !== 1) throw Error("Unexpected feedback model");
  for (const key of ["contrast", "target"]) {
    const weights = model[key];
    if (!Array.isArray(weights) || weights.length !== limits.length ||
        !weights.every((r,i) => Array.isArray(r) && r.length === width &&
          r.every(v => Number.isFinite(v) && Math.abs(v) <= limits[i])))
      throw Error("Invalid feedback gains");
  }
  return model;
}

export function curve(weights, amount) {
  return row.map(k => k < 0 ? Array(width+1).fill(0) : [...weights[k].map(x => x*amount), 0]);
}

export function onsets(score) {
  return events(score).filter(e => e.stop === "p");
}

export function applyFeedback(pcm, score, model, setting) {
  const eligible = onsets(score);
  if (!eligible.length) return pcm;
  const out = pcm.slice();
  const gains = curve(model[setting.fit], setting.amount);
  let end = 0;
  for (const event of eligible) {
    const patch = prepareStop(pcm, event);
    if (patch.start < end) throw Error("Overlapping onsets");
    renderStop(pcm, out, patch, gains);
    end = patch.end;
  }
  return out;
}

// Export the exact linear map from amplitude offsets to sample offsets.
// The optimizer handles conversion from dB and clipping separately.
export function basis(patch) {
  const { start, end, channels, left, right, mix, fade } = patch;
  const columns = width*limits.length;
  const matrix = new Float64Array((end-start)*columns);
  for (let i=0; i<end-start; i++) {
    const a = row[left[i]], b = row[right[i]];
    for (let j=0; j<width; j++) {
      const x = channels[j][i]*fade[i];
      if (a >= 0) matrix[i*columns+a*width+j] += (1-mix[i])*x;
      if (b >= 0) matrix[i*columns+b*width+j] += mix[i]*x;
    }
  }
  return matrix;
}
