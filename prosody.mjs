import { syllable } from "./plan.mjs";

const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const weak = new Set(
  "a an and are as at be but by can do for from he her him his I in is it its me my of on or our she that the them this to was we were with you your"
    .toLowerCase()
    .split(" "),
);

// Shared by the fitting script and speech planner. Model each duration
// in seconds. Prefixes distinguish the two sides of the vowel.
export function timingFeatures(ipa, index, count) {
  const { onset, nucleus, coda } = syllable(ipa);
  const x = {
    bias: 1,
    first: +(index === 0),
    last: +(index === count - 1),
    long: +(nucleus.length === 2 || "iuɑɔɝ".includes(nucleus)),
    ["v:" + nucleus]: 0.6,
    left: onset.length,
    right: coda.length,
  };
  for (const [side, phones] of [
    ["on", onset],
    ["off", coda],
  ]) {
    for (const c of phones) {
      const name =
        side +
        ":" +
        ("sʃvfzθðʒ".includes(c)
          ? "air"
          : "ptkbdɡ".includes(c)
            ? "stop"
            : "sonorant");
      x[name] = (x[name] || 0) + 1;
    }
  }
  return x;
}

export function timing(x, weights) {
  const y = [0, 0, 0];
  for (const [key, value] of Object.entries(x)) {
    if (weights[key])
      for (let k = 0; k < 3; k++) y[k] += weights[key][k] * value;
  }
  return [
    x.left ? clamp(y[0], 0.029 * x.left, 0.088 * x.left) : 0,
    clamp(y[1], 0.072, 0.245),
    x.right ? clamp(y[2], 0.026 * x.right, 0.09 * x.right) : 0,
  ];
}

export function phrase(tokens, mark, { pitch, speed, expression }, weights) {
  const base = 69 + 12 * Math.log2(pitch / 440);
  const n = tokens.length;
  const accent = tokens.map(({ stress, word }, i) =>
    stress === 0
      ? 0.12
      : weak.has(word) && i < n - 1
        ? 0.23
        : stress === 2
          ? 0.55
          : 1,
  );
  let focus = accent.lastIndexOf(1);
  if (focus < 0) focus = n - 1;
  // A yes/no question rises across the final stress. Wh-questions
  // normally end low. The knots at syllable boundaries are shared.
  const question =
    mark === "?" &&
    !/^(who|where|what|why|how|when|which)$/i.test(tokens[0].word);
  const terminal = question
    ? 4.4
    : mark === ","
      ? 1.4
      : mark === "!"
        ? -4.2
        : -3.6;
  const contour = (offset) => clamp(base + expression * offset, 36, 84);
  const centers = accent.map((a, i) => {
    const decline = 1.4 - (3 * i) / Math.max(1, n - 1);
    const emphasis =
      i === focus ? (question ? -1.5 : mark === "!" ? 3 : 1.6) : 0;
    return decline + 2.2 * (a - 0.55) + emphasis;
  });
  const edges = Array.from({ length: n + 1 }, (_, i) =>
    i === 0
      ? 0.25
      : i === n
        ? terminal
        : 0.5 * (centers[i - 1] + centers[i]) - 0.8,
  );
  return tokens.map(({ ipa }, i) => {
    const x = timingFeatures(ipa, i, n);
    const [a, b, c] = timing(x, weights);
    const strength = accent[i];
    const onset = a / speed,
      coda = c / speed;
    const duration = (a + c + b * (0.65 + 0.35 * strength)) / speed;
    const curve = [edges[i], centers[i], edges[i + 1]].map(contour);
    return [
      curve[1],
      duration,
      ipa,
      {
        onset,
        coda,
        pitch: curve,
        gain: 0.68 + 0.26 * strength + (i === focus ? 0.1 : 0),
      },
    ];
  });
}
