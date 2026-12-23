// Use the /p/ member's duration, pitch knots, and stress for both readings.
// Only Voxel takes this path. Kokoro receives its own pronunciation string.
import { plan } from "../plan.mjs";

export function matchStopClock(reference, line, symbol) {
  const ipa = reference.map(note => note[2]).join("");
  if (!["p", "k"].includes(symbol) || ipa.match(/[pk]/g)?.join("") !== "p" ||
      reference.length !== line.length)
    throw Error("Expected a single /p/ on the reference clock");
  const matched = reference.map((note, i) => {
    const text = note[2].replace("p", symbol);
    if (text !== line[i][2]) throw Error("Unmatched stop context");
    return note.with(2, text);
  });
  const a = plan(reference).phones, b = plan(matched).phones;
  if (a.length !== b.length || a.some((p, j) =>
    p.start !== b[j].start || p.end !== b[j].end || p.burst !== b[j].burst ||
    (p.symbol === "p" ? symbol : p.symbol) !== b[j].symbol))
    throw Error("Mismatched paired phone clocks");
  return matched;
}
