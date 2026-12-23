import { consonantDuration, syllabics, syllable } from "./plan.mjs";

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
  // The duration models predate these nuclei. Borrow a schwa's timing
  // for syllabic consonants and the stressed rhotic vowel's for /ɜ/.
  const key = syllabics.includes(nucleus)
    ? "ə"
    : nucleus === "ɜ"
      ? "ɝ"
      : nucleus;
  const x = {
    bias: 1,
    first: +(index === 0),
    last: +(index === count - 1),
    long: +(key.length === 2 || "iuɑɔɝ".includes(key)),
    ["v:" + key]: 0.6,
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
          : "ptkbdɡɾʔ".includes(c)
            ? "stop"
            : "sonorant");
      x[name] = (x[name] || 0) + 1;
    }
  }
  return x;
}

function predict(x, weights) {
  const y = [0, 0, 0];
  for (const [key, value] of Object.entries(x)) {
    if (weights[key])
      for (let k = 0; k < 3; k++) y[k] += weights[key][k] * value;
  }
  return y;
}

export function timing(x, weights) {
  const y = predict(x, weights);
  return [
    x.left ? clamp(y[0], 0.029 * x.left, 0.088 * x.left) : 0,
    clamp(y[1], 0.072, 0.245),
    x.right ? clamp(y[2], 0.026 * x.right, 0.09 * x.right) : 0,
  ];
}

// Use local stress and sound classes. Repeated words count separately.
// Fit the same features that the browser computes for each syllable.
export function rhythmFeatures(tokens, i) {
  const { ipa, stress, continuation } = tokens[i];
  const x = timingFeatures(ipa, i, tokens.length);
  const { onset, coda } = syllable(ipa);
  for (const [side, phones] of [
    ["begin", onset],
    ["end", coda],
  ]) {
    for (const phone of phones) {
      const key = side + ":" + phone;
      x[key] = (x[key] ?? 0) + 0.55;
    }
  }
  const left = tokens[i - 1],
    right = tokens[i + 1];
  return {
    ...x,
    stressed: +(stress === 1),
    secondary: +(stress === 2),
    inside: +!!continuation,
    continues: +!!right?.continuation,
    afterStress: +(left?.stress === 1),
    beforeStress: +(right?.stress === 1),
    contactLeft: +!!(left && onset.length && syllable(left.ipa).coda.length),
    contactRight: +!!(right && coda.length && syllable(right.ipa).onset.length),
    lastStress: +(stress === 1 && !right),
    beforeLast: +(i === tokens.length - 2),
    voicedEnd: +!!(coda.length && "bɡdvzðʒmnŋlɹɾ".includes(coda[0])),
  };
}

function contextualTiming(x, weights) {
  const [start, vowel, end] = predict(x, weights);
  return [
    clamp(start, 0.025 * x.left, 0.115 * x.left),
    clamp(vowel, 0.052, x.last ? 0.32 : 0.24),
    clamp(end, 0.021 * x.right, 0.122 * x.right),
  ];
}

// Match the short gestures in the sung planner. Other phones retain
// their share of the predicted duration when a cluster contains one.
function shortGestures(phones, seconds) {
  let total = 0;
  for (const phone of phones)
    total += "ɾʔ".includes(phone)
      ? consonantDuration(phone)
      : seconds / phones.length;
  return total;
}

// Fit the same pitch knots the source interpolates. Stress, distance to
// the focus, and question type can each affect the turn at the end.
export function deliveryFeatures(tokens, mark, accent = strengths(tokens)) {
  const last = tokens.length - 1;
  const focus = focusIndex(accent);
  const question = mark === "?";
  const rising = question && !wh.test(tokens[0].word);
  return tokens.map((token, i) => {
    const position = i / Math.max(1, last);
    const final = +(i === last);
    const tail = Math.max(0, 1 - (last - i) / 3);
    const strength = accent[i];
    return {
      ...rhythmFeatures(tokens, i),
      position,
      arc: 4 * position * (1 - position),
      short: Math.min(1, 4 / tokens.length),
      second: +(i === 1),
      focus: +(i === focus),
      preFocus: +(i + 1 === focus),
      postFocus: +(i > focus),
      strength,
      firstStrong: +(i === 0) * strength,
      finalStrong: final * strength,
      prior: accent[i - 1] ?? 0,
      next: accent[i + 1] ?? 0,
      strongTail: tail * strength,
      question: +question,
      questionTail: +question * tail,
      questionEnd: +question * final,
      rising: +rising,
      riseTail: +rising * tail,
      riseFocus: +(rising && i === focus),
      riseEnd: +rising * final,
      exclamation: +(mark === "!"),
    };
  });
}

const wh = /^(who|where|what|why|how|when|which)$/i;
function strengths(tokens) {
  return tokens.map(({ stress, word }, i) =>
    stress === 0
      ? 0.12
      : weak.has(word) && i < tokens.length - 1
        ? 0.23
        : stress === 2
          ? 0.55
          : 1,
  );
}

function focusIndex(accent) {
  const i = accent.lastIndexOf(1);
  return i < 0 ? accent.length - 1 : i;
}

const blend = (a, b, mix) => a + mix * (b - a);

export const deliveryModes = {
  classic: { pitchMix: 0, timingMix: 0 },
  pitch: { pitchMix: 1, timingMix: 0 },
  timing: { pitchMix: 0, timingMix: 1 },
  half: { pitchMix: 0.5, timingMix: 0.5 },
  full: { pitchMix: 1, timingMix: 1 },
};

export function phrase(
  tokens,
  mark,
  { pitch, speed, expression, intonation = "auto", rhythm = 0 },
  weights,
  contextual,
  profile,
) {
  const base = 69 + 12 * Math.log2(pitch / 440);
  const n = tokens.length;
  const accent = strengths(tokens);
  const focus = focusIndex(accent);
  const features = profile ? deliveryFeatures(tokens, mark, accent) : null;
  // A yes/no question rises across the final stress. Wh-questions
  // normally end low. The knots at syllable boundaries are shared.
  const ending = mark === "," ? "auto" : intonation;
  const rising =
    ending === "rise" ||
    (ending === "auto" && mark === "?" && !wh.test(tokens[0].word));
  const emphatic = ending === "auto" && mark === "!";
  const terminal = rising ? 4.4 : mark === "," ? 1.4 : emphatic ? -4.2 : -3.6;
  const contour = (offset) =>
    intonation === "level" ? base : clamp(base + expression * offset, 36, 84);
  const centers = accent.map((a, i) => {
    const decline = 1.4 - (3 * i) / Math.max(1, n - 1);
    const emphasis = i === focus ? (rising ? -1.5 : emphatic ? 3 : 1.6) : 0;
    return decline + 2.2 * (a - 0.55) + emphasis;
  });
  const edges = Array.from({ length: n + 1 }, (_, i) =>
    i === 0
      ? 0.25
      : i === n
        ? terminal
        : 0.5 * (centers[i - 1] + centers[i]) - 0.8,
  );
  if (features && profile.pitchMix && intonation === "auto" && mark !== ",") {
    const mix = profile.pitchMix;
    const targets = features.map((x) => predict(x, profile.pitch));
    for (let i = 0; i < n; i++) {
      const [left, center] = targets[i];
      const edge = i ? (targets[i - 1][2] + left) / 2 : left;
      edges[i] = blend(edges[i], clamp(edge, -7, 7), mix);
      centers[i] = blend(centers[i], clamp(center, -7, 7), mix);
    }
    edges[n] = blend(edges[n], clamp(targets[n - 1][2], -7, 7), mix);
  }
  if (ending === "fall-rise") {
    // Put the dip inside the final syllable, even in a one-word answer.
    edges[n - 1] = Math.max(0.25, edges[n - 1]);
    centers[n - 1] = -3.6;
    edges[n] = 2.2;
  }
  return tokens.map(({ ipa }, i) => {
    const x = timingFeatures(ipa, i, n);
    const [a, b, c] = timing(x, weights);
    const strength = accent[i];
    const original = [a, b * (0.65 + 0.35 * strength), c];
    let parts = original;
    if (rhythm) {
      let target = contextualTiming(rhythmFeatures(tokens, i), contextual);
      if (features && profile.timingMix) {
        const trained = contextualTiming(features[i], profile.timing);
        target = target.map((t, k) => blend(t, trained[k], profile.timingMix));
      }
      parts = original.map((x, j) => x + (target[j] - x) * rhythm);
    }
    if (/[ɾʔ]/u.test(ipa)) {
      const { onset, coda } = syllable(ipa);
      parts[0] = shortGestures(onset, parts[0]);
      parts[2] = shortGestures(coda, parts[2]);
    }
    // An explicit length mark affects only the vowel. A sung score
    // supplies its own durations and never passes through this planner.
    if (/[ː:]/u.test(ipa)) parts[1] *= 1.5;
    else if (ipa.includes("ˑ")) parts[1] *= 1.25;
    const onset = parts[0] / speed,
      coda = parts[2] / speed;
    const duration = (parts[0] + parts[2] + parts[1]) / speed;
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
