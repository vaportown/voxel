// Compare the frozen predictor with itself under a change of stop place.
// A single foil pass swaps every /p,k/ in the line. This isolates one
// segment on the single-stop panel and measures a joint change elsewhere.
import { frames } from "../contour.mjs";
import { plan, vowel } from "../plan.mjs";
import { power } from "./phase-blend.mjs";
import { match } from "./shape-contrast.mjs";

export const place = {
  pc0: { edge: true, burst: false },
  pc1: { edge: false, burst: true },
  pc2: { edge: true, burst: true },
  pc3: { edge: true, burst: true, directional: true },
};
const stop = p => p?.symbol === "p" || p?.symbol === "k";
const joined = (a, b) => a?.linked && a.group === b?.group && Math.abs(a.end - b.start) < 1e-7;
const fade = seconds => .5 + .5 * Math.cos(Math.PI * Math.min(1, seconds / .04));

function weight(phones, j, t, mode) {
  const p = phones[j];
  // pc3 leaves codas to the preceding vowel and onsets to the release.
  if (stop(p) && p.burst && mode.burst)
    return !mode.directional || p.start < p.group.start ? 1 : 0;
  if (!mode.edge || !Object.hasOwn(vowel, p.symbol)) return 0;
  // Approach a coda closure or leave an onset burst. Stay inside the
  // adjacent vowel segment, including only the near segment of a diphthong.
  const left = phones[j - 1], right = phones[j + 1];
  return Math.max(
    !mode.directional && stop(left) && left.burst && joined(left, p) ? fade(t - p.start) : 0,
    stop(right) && !right.burst && joined(p, right) ? fade(p.end - t) : 0,
  );
}

function separate(row, foil, amount) {
  for (const x of [row, foil])
    if (x?.length !== 40 || !x.every(v => v >= -110 && v <= 0))
      throw Error("Expected 40 active bands from -110 to 0 dB");
  // Subtract the foil's level difference before clipping the spectral
  // contrast. Bound the final displacement including the power correction.
  const level = 10 * Math.log10(power(row) / power(foil));
  const shaped = Float64Array.from(row, (db, k) =>
    db + amount * Math.max(-6, Math.min(6, db - foil[k] - level)));
  return match(row, shaped, 6 * amount);
}

export function distinguish(line, score, rows, mode, predict) {
  if (!score.phones.some(stop)) return rows;
  const other = line.map(([pitch, duration, ipa, speech]) => speech
    ? [pitch, duration, ipa.replace(/[pk]/g, c => c === "p" ? "k" : "p"), speech]
    : [pitch, duration, ipa]);
  const foil = plan(other, score.lead);
  if (foil.phones.length !== score.phones.length || foil.phones.some((p, j) =>
    p.start !== score.phones[j].start || p.end !== score.phones[j].end))
    throw Error("Stop substitution changed the frame clock");
  const inputs = [...frames(other, rows.length, score.lead, foil, 4)];
  // m4 reads four neighboring outputs of predictWide. Each output
  // reads up to twelve more prior frames. Both stop at a null input.
  // Keep the full clock so nearby edits can share their context.
  const radius = 4 + 12;
  const sparse = Array(inputs.length).fill(null);
  const amounts = new Float64Array(inputs.length);
  let j = 0;
  for (let i = 0; i < inputs.length; i++) {
    if (!inputs[i]) continue;
    const t = i * .01;
    while (score.phones[j].end <= t) j++;
    amounts[i] = weight(score.phones, j, t, mode);
    if (!amounts[i]) continue;
    for (let k = i; k >= i - radius && inputs[k]; k--) sparse[k] = inputs[k];
    for (let k = i + 1; k <= i + radius && inputs[k]; k++) sparse[k] = inputs[k];
  }
  if (!amounts.some(Boolean)) return rows;
  const counter = predict(sparse);
  if (counter.length !== rows.length) throw Error("Mismatched stop predictions");
  return rows.map((row, i) => amounts[i] ? separate(row, counter[i], amounts[i]) : row);
}
