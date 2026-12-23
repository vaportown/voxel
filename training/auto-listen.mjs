// Probe settings and vowels outside the fixed /ɑ/ quality audit. Both
// renderers receive the same assignments and the same noise seeds.
import { pathToFileURL } from "node:url";
import { presets, rate } from "../singer.mjs";
import { analyze } from "../trajectory.mjs";
import { renderVoice, selected } from "../voice.mjs";

export const hz = 200;
const pitch = 69 + 12 * Math.log2(hz / 440);
const rules = {
  breath: {
    feature: "correlation2T",
    direction: -1,
    tolerance: 0.01,
    range: [0.65, 0.9],
  },
  effort: {
    feature: "trebleToBassDb",
    direction: 1,
    tolerance: 0.2,
    range: [0.78, 0.95],
  },
  scale: {
    feature: "centroidHz",
    direction: -1,
    tolerance: 5,
    range: [0.89, 0.97],
  },
  roughness: {
    feature: "alternateCycles",
    direction: 1,
    tolerance: 0.01,
    range: [0.52, 0.85],
  },
};
const controls = Object.keys(rules);
const baseline = Object.fromEntries(controls.map((k) => [k, presets.lyric[k]]));

export function design(seed) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
    throw Error("Use an integer seed from 0 through 4294967295.");
  const next = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0);
  const random = () => next() / 2 ** 32;
  function shuffle(values) {
    for (let i = values.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [values[i], values[j]] = [values[j], values[i]];
    }
    return values;
  }
  const probes = shuffle([..."iɪeɛæaɒɔoʊuʌəɜɝɚ"])
    .slice(0, 8)
    .map((ipa) => ({ ipa, seed: next(), changes: {}, side: {} }));
  for (const key of controls) {
    const [lo, hi] = rules[key].range;
    const order = shuffle([..."AAAABBBB"]);
    for (const probe of probes) {
      probe.changes[key] = +(lo + random() * (hi - lo)).toFixed(3);
      probe.side[key] = order.pop();
    }
  }
  return probes;
}

function correlation(pcm, lag) {
  let xy = 0,
    xx = 0,
    yy = 0;
  for (let i = lag; i < pcm.length; i++) {
    const x = pcm[i - lag],
      y = pcm[i];
    xy += x * y;
    xx += x * x;
    yy += y * y;
  }
  return xy / Math.sqrt(xx * yy);
}

export function features(pcm) {
  const t = rate / hz;
  const one = correlation(pcm, t),
    two = correlation(pcm, 2 * t);
  const frames = analyze(pcm).slice(2, -2);
  let low = 0,
    high = 0,
    center = 0,
    energy = 0;
  // Restore approximate band widths when integrating mean bin power.
  for (const frame of frames) {
    for (let i = 0; i < frame.length; i++) {
      const f = 700 * Math.expm1((i * Math.log1p(10000 / 700)) / 39);
      const power = 10 ** (frame[i] / 10) * (700 + f);
      if (f < 1000) low += power;
      if (f > 2000) high += power;
      if (f >= 350 && f <= 3500) {
        center += power * f;
        energy += power;
      }
    }
  }
  const result = {
    correlation2T: two,
    alternateCycles: two - one,
    trebleToBassDb: 10 * Math.log10(high / low),
    centroidHz: center / energy,
  };
  if (!Object.values(result).every(Number.isFinite))
    throw Error("Missing vowel energy.");
  return result;
}

// Only reveal the assignment after the decision on the two measurements.
export function choose(key, a, b) {
  const { direction, tolerance } = rules[key];
  const delta = direction * (a - b);
  if (!Number.isFinite(delta)) throw Error("Expected finite measurements.");
  return Math.abs(delta) <= tolerance ? "tie" : delta > 0 ? "A" : "B";
}

function measure(mode, { ipa, seed }, change) {
  const note = [pitch, 0.5, ipa];
  if (mode === "source")
    note.push({ pitch: [pitch, pitch, pitch], gain: 1, onset: 0, coda: 0 });
  const voice = { lead: 0, vibrato: 0, seed, ...baseline, ...change };
  const pcm = renderVoice([note], voice, mode);
  if (pcm.length !== rate / 2 || !pcm.every((x) => Math.abs(x) <= 1))
    throw Error("Invalid vowel render.");
  return features(pcm.subarray(0.15 * rate, 0.35 * rate));
}

export function evaluate(mode, probes, read = measure) {
  const result = {};
  for (const key of controls)
    result[key] = {
      wins: 0,
      misses: 0,
      ties: 0,
      meanChange: 0,
      same: { ties: 0, nonTies: 0 },
    };
  for (const probe of probes) {
    const neutral = read(mode, probe, {});
    const repeat = read(mode, probe, {});
    for (const key of controls) {
      const { feature } = rules[key];
      const score = result[key];
      const x = neutral[feature];
      const y = read(mode, probe, { [key]: probe.changes[key] })[feature];
      const side = probe.side[key];
      const pick = side === "A" ? choose(key, y, x) : choose(key, x, y);
      score[pick === "tie" ? "ties" : pick === side ? "wins" : "misses"]++;
      score.meanChange += (y - x) / probes.length;
      const same = choose(key, x, repeat[feature]);
      score.same[same === "tie" ? "ties" : "nonTies"]++;
    }
  }
  return result;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [arg = "1729", ...extra] = process.argv.slice(2);
  if (extra.length || !/^\d+$/.test(arg))
    throw Error(
      "Run node training/auto-listen.mjs [seed] with an optional integer seed.",
    );
  const seed = Number(arg);
  const probes = design(seed);
  console.log(
    JSON.stringify(
      {
        seed,
        hz,
        method: selected,
        baseline,
        rules,
        probes,
        source: evaluate("source", probes),
        sung: evaluate("sung", probes),
        scoring:
          "A win identifies the changed side from one acoustic feature. Mean change is the changed value minus baseline in feature units.",
        limits: [
          "These isolated vowels at one pitch differ from the fixed audit. They may occur in model training.",
          "Same-setting repeats share a noise seed and test determinism. All four features share each repeat.",
          "Tolerances are numerical. The scores cannot establish audibility, intelligibility, naturalness, or preference.",
        ],
      },
      null,
      2,
    ),
  );
}
