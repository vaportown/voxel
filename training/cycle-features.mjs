// The periodicity predictor sees the same planned phone features at fit
// time and at playback. Teacher times and audio supply only the labels.
import { transitionDimensions } from "../contour.mjs";

export const periodicDimensions = 178;

export function periodicFeatures(input) {
  if (input?.length !== transitionDimensions)
    throw Error("Expected one active v4 speech frame");
  const out = new Array(periodicDimensions);
  let index = 0;
  function copy(start, end, scale = 1) {
    for (let i = start; i < end; i++) out[index++] = input[i] / scale;
  }
  // Current phone or release, then position and distance to each edge.
  copy(80, 120, 2);
  copy(200, 204);
  copy(204, 205, 2); // duration, capped at 200 ms
  copy(205, 207); // burst and voicing
  copy(207, 208, 2); // syllable gain
  copy(208, 210); // attack and release
  // Nearest distinct phones on the left and right. Preserve their
  // distance weights and the separate place codes for stop bursts.
  copy(210, 288, 1.2);
  copy(288, 306);
  copy(306, 312, 2);
  // Manner integrated over both halves of the analysis window and
  // six release features, including bursts between frame centers.
  copy(312, 332);
  copy(364, 370);
  for (let i = 0; i < out.length; i++) {
    if (!Number.isFinite(out[i])) throw Error("Nonfinite periodicity input");
    out[i] = Math.min(1, Math.max(0, out[i]));
  }
  return out;
}
