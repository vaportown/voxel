import { consonant } from "../plan.mjs";

export const edges = {
  eg0: { backup: "m4", kind: "obstruents" },
  eg1: { backup: "n5", kind: "obstruents" },
  eg2: { backup: "n5", kind: "all" },
  eg3: { backup: "n5", kind: "sonorants" },
};

function selected(p, kind) {
  if (p.syllabic || !consonant.includes(p.symbol)) return false;
  const sonorant = "mnŋwlɹjɾ".includes(p.symbol);
  return kind === "all" || (kind === "sonorants" ? sonorant : !sonorant);
}

// Restore the entire consonant, including closures and bursts. Crossfade in
// dB over 30 ms on either side. Overlapping shoulders take the nearest edge.
export function focus(phones, inputs, tuned, backup, { kind }) {
  if (!["all", "obstruents", "sonorants"].includes(kind) ||
      tuned.length !== inputs.length || backup.length !== inputs.length)
    throw Error("Expected a consonant class and matching frame arrays");
  const mix = new Float32Array(inputs.length);
  for (let first = 0; first < phones.length;) {
    let last = first;
    while (last + 1 < phones.length && phones[last].linked !== false &&
           Math.abs(phones[last].end - phones[last + 1].start) < 1e-7) last++;
    const begin = phones[first].start, end = phones[last].end;
    for (let j = first; j <= last; j++) {
      const p = phones[j];
      if (!selected(p, kind)) continue;
      const start = Math.max(0, Math.floor((p.start - .03) * 100));
      for (let i = start; i < mix.length && i * .01 < p.end + .03; i++) {
        const t = i * .01;
        if (!inputs[i] || t < begin || t >= end) continue;
        const u = Math.max(0, 1 - Math.max(0, p.start - t, t - p.end) / .03);
        mix[i] = Math.max(mix[i], u * u * (3 - 2 * u));
      }
    }
    first = last + 1;
  }
  for (let i = 0; i < mix.length; i++) {
    const a = mix[i];
    if (a > 0) tuned[i] = a === 1 ? backup[i].slice()
      : tuned[i].map((x, j) => x + a * (backup[i][j] - x));
  }
  return tuned;
}
