import { plan } from "./plan.mjs";
import { rate } from "./tract.mjs";

const display = (frames) => Number((frames / rate).toFixed(5));

// Fit the complete take, including lead and explicit rests. Weight keys
// count syllables from zero, skipping rests. Zero locks a syllable.
export function retime(line, seconds, { lead = 0.2, weights = {} } = {}) {
  const score = plan(line, lead);
  if (!score.notes[0].speech) throw Error("Retiming requires a speech line.");
  if (!Number.isFinite(seconds) || seconds <= 0)
    throw Error("Target seconds must be a positive number.");
  if (
    !weights ||
    typeof weights !== "object" ||
    ![Object.prototype, null].includes(Object.getPrototypeOf(weights))
  )
    throw Error("Supply weights as an object keyed by syllable index.");
  const factors = new Map();
  for (const key of Reflect.ownKeys(weights)) {
    if (
      typeof key !== "string" ||
      !/^(0|[1-9][0-9]*)$/.test(key) ||
      Number(key) >= score.notes.length
    )
      throw Error("Invalid syllable index " + String(key));
    const value = weights[key];
    if (!Number.isFinite(value) || value < 0)
      throw Error("Syllable weights must be finite and nonnegative.");
    factors.set(Number(key), value);
  }

  const free = [];
  let index = 0;
  let fixed = lead;
  let minimum = lead;
  let maximum = lead;
  let lo = Infinity;
  let hi = -Infinity;
  const result = line.map((row) => {
    const copy = row.slice();
    const [, duration, , g] = row;
    if (g) copy[3] = { ...g, pitch: g.pitch.slice() };
    const weight = g ? (factors.get(index++) ?? 1) : 0;
    if (!weight) {
      fixed += duration;
      minimum += duration;
      maximum += duration;
      return copy;
    }

    // Do not shorten a nucleus below 40 ms or lengthen a shorter one by force.
    const margins = g.onset + g.coda;
    const floor = Math.min(duration, margins + 0.04);
    const size = Math.log(duration - margins) + Math.log(weight);
    minimum += floor;
    maximum += 12;
    lo = Math.min(lo, Math.log(floor - margins) - size);
    hi = Math.max(hi, Math.log(12 - margins) - size);
    free.push({ copy, margins, floor, size });
    return copy;
  });

  // Sum bounds in playback order and solve for the centre of the requested
  // sample. A search directly on a half-sample boundary can round either way.
  const frames = Math.round(seconds * rate);
  const min = Math.round(minimum * rate);
  const max = Math.round(Math.min(lead + 600, maximum) * rate);
  if (frames < min || frames > max) {
    if (min === max)
      throw RangeError(
        "Target must be " + display(min) + " seconds (" + min + " frames).",
      );
    throw RangeError(
      "Target must fit between " +
        display(min) +
        " and " +
        display(max) +
        " seconds.",
    );
  }
  if (!free.length || (seconds === score.seconds && !factors.size))
    return result;
  seconds = Math.min(lead + 600, frames / rate);
  if (seconds <= minimum || seconds >= maximum) {
    for (const { copy, floor } of free)
      copy[1] = seconds <= minimum ? floor : 12;
    return result;
  }

  // Solve for one common vowel scale with every duration clamped. Searching
  // in log space keeps the ratios usable even for very different weights.
  for (let i = 0; i < 60; i++) {
    const scale = (lo + hi) / 2;
    let total = fixed;
    for (const { copy, margins, floor, size } of free) {
      copy[1] = Math.min(12, Math.max(floor, margins + Math.exp(size + scale)));
      total += copy[1];
    }
    if (Math.abs(total - seconds) < 1e-11) break;
    if (total < seconds) lo = scale;
    else hi = scale;
  }
  return result;
}
