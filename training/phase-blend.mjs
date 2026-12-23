// Keep w12 through every consonant. A frame centered less than 15 ms
// inside a vowel would overlap the consonant in the 30 ms Hann window.
import { vowel } from "../plan.mjs";

export const blends = {
  b0: { shape: "full", level: "free" },
  b1: { shape: "full", level: "w12" },
  b2: { shape: "full", level: "w12", onsetMs: 35 },
  b3: { shape: "full", level: "w12", codaMs: 35 },
  b4: { shape: "mid", level: "w12" },
  b5: { shape: "outer", level: "w12" },
  b6: { shape: "full", level: "w12", smooth: 0.5 },
  b7: { shape: "full", level: "w12", smooth: -0.35 },
  b8: { shape: "broad", level: "w12" },
  b9: { shape: "detail", level: "w12" },
};

function ease(x) {
  const u = Math.min(1, Math.max(0, x));
  return u * u * (3 - 2 * u);
}

const span = Math.log1p(10000 / 700);
const mid = Float64Array.from({ length: 40 }, (_, j) => {
  const hz = 700 * Math.expm1(span * j / 39);
  return ease((hz - 200) / 200) * ease((3900 - hz) / 1000);
});

// trajectory.mjs stores the mean bin power per triangular filter. Undo
// that normalization before comparing predicted energy across spectra.
const bins = new Float64Array(40);
for (let k = 0; k * 24000 / 1024 <= 10000; k++) {
  const u = 39 * Math.log1p(k * 24000 / 1024 / 700) / span;
  const j = Math.floor(u);
  bins[j] += 1 - (u - j);
  bins[j + 1] += u - j;
}

export function power(row) {
  let sum = 0;
  for (let j = 0; j < 40; j++) sum += bins[j] * 10 ** (row[j] / 10);
  return sum;
}

// Split the difference in dB into a broad envelope and fine peaks. Their
// sum reproduces the original difference even at the first and last band.
function broad(change, j) {
  let sum = 0;
  for (let k = -4; k <= 4; k++)
    sum += (5 - Math.abs(k)) * change[Math.max(0, Math.min(39, j + k))];
  return sum / 25;
}

export function blend(source, inputs, rows, previous, settings) {
  if (inputs.length !== rows.length || rows.length !== previous.length)
    throw Error("Expected matched speech frames.");
  const { shape, onsetMs = 15, codaMs = 15, smooth = 0, level } = settings;
  const { phones } = source.score;
  // Diphthongs share one span. A change of vowel target inside a syllable
  // must not restart the transition to d2.
  const ends = new Map();
  for (const p of phones)
    if (p.symbol in vowel) ends.set(p.group, p.end);

  let cursor = 0;
  const change = new Float64Array(40);
  return previous.map((ref, i) => {
    const out = new Float32Array(ref);
    if (!inputs[i]) return out;
    const t = i * 0.01;
    while (phones[cursor] && phones[cursor].end <= t) cursor++;
    const p = phones[cursor];
    if (!p || t < p.start || !(p.symbol in vowel)) return out;
    const left = t - p.group.start - onsetMs / 1000;
    const right = ends.get(p.group) - t - codaMs / 1000;
    const weight = ease(Math.min(left, right) / 0.02);
    if (!weight) return out;
    const temporal = smooth && inputs[i - 1] && inputs[i + 1];
    for (let j = 0; j < 40; j++) {
      const delta = rows[i][j] - ref[j];
      // Both neighbors lie in this nucleus because of the margin above.
      if (temporal) {
        const a = rows[i - 1][j] - previous[i - 1][j];
        const b = rows[i + 1][j] - previous[i + 1][j];
        change[j] = delta + smooth * ((a + b) / 2 - delta);
      } else change[j] = delta;
    }
    for (let j = 0; j < 40; j++) {
      let db = change[j];
      if (shape === "mid") db *= mid[j];
      if (shape === "outer") db *= 1 - mid[j];
      if (shape === "broad") db = broad(change, j);
      if (shape === "detail") db -= broad(change, j);
      out[j] += weight * db;
    }
    const gain = level === "w12" ? 10 * Math.log10(power(ref) / power(out)) : 0;
    for (let j = 0; j < 40; j++)
      out[j] = Math.max(-110, Math.min(0, out[j] + gain));
    return out;
  });
}
