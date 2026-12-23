// Absolute seconds on the speech renderer's clock. Keep adjacent gestures
// separate so a release can be protected independently of its closure.
import { plan } from "../plan.mjs";

export function obstruents(line) {
  const { phones, seconds } = plan(line);
  const spans = [];
  for (const [i, p] of phones.entries()) {
    if (!p.group.speech) continue;
    // The glottal stop has no burst. /h/ uses the vowel tract without
    // the noise filter that marks the other fricatives.
    const kind = p.burst ? "burst" : p.noise || p.symbol === "h" ? "fricative"
      : "pbtdkɡʔ".includes(p.symbol) ? "closure" : null;
    if (!kind) continue;
    // Summing cluster lengths can put an end a few ulps past the next onset.
    const end = Math.min(p.end, phones[i + 1]?.start ?? seconds);
    if (end > p.start) spans.push([p.start, end, kind]);
  }
  return spans;
}
