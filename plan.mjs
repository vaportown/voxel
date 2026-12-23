// Frequencies in Hz at the reference tract length. These are design targets,
// not measurements of a singer. Consonants have moving neighbours as well.
export const vowel = {
  i: [295, 2410, 3080],
  ɪ: [425, 2110, 2950],
  e: [465, 2260, 3030],
  ɛ: [620, 1940, 2830],
  æ: [810, 1770, 2760],
  a: [840, 1460, 2740],
  ɑ: [890, 1140, 2610],
  ɒ: [680, 1020, 2470],
  ɔ: [560, 920, 2550],
  o: [460, 880, 2540],
  ʊ: [420, 1190, 2530],
  u: [330, 850, 2330],
  ʌ: [670, 1310, 2620],
  ə: [510, 1510, 2670],
  ɜ: [570, 1480, 2470],
  ɝ: [510, 1380, 1720],
  ɚ: [450, 1400, 1780],
};
const sonorant = {
  l: [390, 1090, 2830],
  ɹ: [385, 1240, 1580],
  w: [285, 710, 2240],
  j: [270, 2630, 3270],
  m: [265, 1080, 2300],
  n: [275, 1680, 2670],
  ŋ: [290, 2100, 2490],
};
// Turbulence centre, bandwidth, RMS relative to a vowel, voicing.
const friction = {
  s: [6100, 3400, 0.4, 0],
  z: [6100, 2950, 0.21, 0.35],
  ʃ: [3650, 2300, 0.32, 0],
  ʒ: [3440, 2150, 0.23, 0.4],
  f: [4900, 5800, 0.14, 0],
  v: [4100, 4600, 0.1, 0.38],
  θ: [5700, 5400, 0.13, 0],
  ð: [4600, 4800, 0.09, 0.41],
};
const stop = { p: 1200, b: 1100, t: 5400, d: 4500, k: 2650, ɡ: 2350 };
export function consonantDuration(c) {
  if (c in friction) return friction[c][3] ? 0.091 : 0.139;
  if (c in stop) return 0.076;
  if (c === "ɾ") return 0.026;
  if (c === "ʔ") return 0.058;
  return c === "h" ? 0.101 : 0.098;
}
const total = (chars) =>
  chars.reduce((sum, c) => sum + consonantDuration(c), 0);

export const diphthongs = Object.freeze([
  "aɪ",
  "eɪ",
  "aʊ",
  "oʊ",
  "ɔɪ",
  "ɪə",
  "ɛə",
  "ʊə",
]);
export const syllabics = Object.freeze(["n̩", "m̩", "l̩", "ŋ̍"]);

// Use only phones that the tract can synthesize. A tie may connect the
// two vowels of a diphthong or the closure and frication of CH and JH.
export const consonant = Object.keys({
  ...sonorant,
  ...friction,
  ...stop,
  h: 0,
  ɾ: 0,
  ʔ: 0,
}).join("");
const vowels = Object.keys(vowel).join("");
const cluster = `([${consonant}]*)`;
// Accept one mark before the nucleus. A mark between vowels starts
// another syllable, even when those vowels could form a diphthong.
const stress = new RegExp(`^${cluster}[ˈˌ](?=[${consonant}${vowels}])`, "u");
const duration = new RegExp(`([${vowels}˞]̯?̃?|[̩̍])[ːˑ:]`, "gu");
const nucleus = `([${vowels}])̃?(?:[͜͡]?([${vowels}])̯?̃?)?`;
const pattern = new RegExp(`^${cluster}${nucleus}${cluster}$`, "u");
const syllabic = new RegExp(
  `^${cluster}(${syllabics.join("|")})${cluster}$`,
  "u",
);

export function syllable(text) {
  if (typeof text !== "string") throw TypeError("Expected an IPA syllable.");
  const ipa = text
    .normalize("NFD")
    .replace(/^['‘’]/u, "ˈ")
    .replaceAll("g", "ɡ")
    .replaceAll("r", "ɹ")
    .replaceAll("ŋ̩", "ŋ̍")
    .replace(duration, "$1")
    .replace(/ʧ|t[͜͡]ʃ/gu, "tʃ")
    .replace(/ʤ|d[͜͡]ʒ/gu, "dʒ")
    .replace(stress, "$1")
    .replace(/ɜ(̃?)[˞ɹ]/gu, "ɝ$1")
    .replace(/ə(̃?)˞/gu, "ɚ$1");
  const m = pattern.exec(ipa);
  if (m) {
    const [, onset, first, last = "", coda] = m;
    const pair = first + last;
    const nucleus = pair === "əʊ" ? "oʊ" : pair === "eə" ? "ɛə" : pair;
    if (!last || diphthongs.includes(nucleus)) {
      const result = { onset: [...onset], nucleus, coda: [...coda] };
      if (ipa.includes("̃")) result.nasal = true;
      return result;
    }
  }
  const s = syllabic.exec(ipa);
  if (s) {
    const [, onset, nucleus, coda] = s;
    return { onset: [...onset], nucleus, coda: [...coda] };
  }
  throw Error("Expected one supported IPA syllable, got " + text);
}

function consonants(add, chars, start, duration, adjacent) {
  let at = start;
  for (const c of chars) {
    const end = at + (duration * consonantDuration(c)) / total(chars);
    if (c in sonorant) {
      const nasal = "mnŋ".includes(c);
      add(at, end, c, sonorant[c], nasal ? 0.52 : 0.73, undefined, { nasal });
    } else if (c === "ɾ") {
      // The tongue tip meets the ridge briefly while voicing continues.
      add(at, end, c, [335, 1250 + 0.3 * adjacent[1], adjacent[2]], 0.65);
    } else if (c === "ʔ") {
      // Closure at the glottis leaves the oral cavity in vowel position.
      add(at, end, c, adjacent, 0);
    } else if (c === "h") {
      add(at, end, c, adjacent, 0);
    } else {
      const place = "pbfv".includes(c) ? 950 : "kɡ".includes(c) ? 2080 : 1780;
      const target = [340, 0.63 * place + 0.37 * adjacent[1], adjacent[2]];
      if (c in stop) {
        const voiced = "bdɡ".includes(c);
        const release =
          end - Math.min((end - at) * 0.43, voiced ? 0.014 : 0.03);
        add(at, release, c, target, voiced ? 0.17 : 0);
        add(
          release,
          end,
          c,
          target,
          0,
          [stop[c], 3400, voiced ? 0.17 : 0.31],
          { burst: true },
        );
      } else add(at, end, c, target, friction[c][3], friction[c]);
    }
    at = end;
  }
}

// Keep the score's rest boundary even if a sung pickup occupies the gap.
// Lip rounding may start in the preceding consonant cluster, across a
// syllable boundary, but cannot reach back through an intervening vowel.
function contacts(phones) {
  let roundAt;
  for (let i = phones.length - 1; i >= 0; i--) {
    const p = phones[i],
      next = phones[i + 1];
    p.linked = !!next && (p.group === next.group || !next.group.attack);
    if (!p.linked) roundAt = undefined;
    if (p.symbol in vowel || p.syllabic || p.symbol === "w")
      roundAt = "uoʊɔɒw".includes(p.symbol) ? p.start : undefined;
    else if (roundAt !== undefined) p.roundAt = roundAt;
  }
  for (const [i, p] of phones.entries()) {
    if (!p.burst || !p.linked) continue;
    const next = phones[i + 1],
      prior = phones[i - 2]; // skip the closure
    const opens = next.symbol in vowel || "ɹlwj".includes(next.symbol);
    p.damped = !opens;
    p.aspirated =
      opens &&
      "ptk".includes(p.symbol) &&
      !(prior?.linked && prior.symbol === "s");
    // A front vowel brings the tongue contact forward, leaving a shorter
    // cavity in front of a velar stop. Use the vowel's F2 as a proxy.
    if (opens && "kɡ".includes(p.symbol))
      p.releaseHz = 1250 + 0.84 * next.formants[1];
  }
}

// Seconds are absolute. The lead puts the first nucleus on beat zero.
// Pitch knots and articulation are independent so a tie has one release.
export function plan(line, lead = 0.2) {
  if (
    !Array.isArray(line) ||
    !line.length ||
    line.length > 10000 ||
    !Number.isFinite(lead) ||
    lead < 0 ||
    lead > 5
  )
    throw Error("Invalid line or lead");
  const groups = [],
    notes = [],
    phones = [];
  const spoken = line.some((row) => Array.isArray(row) && row.length === 4);
  let t = lead,
    last;
  for (const row of line) {
    if (!Array.isArray(row) || (row.length !== 3 && row.length !== 4))
      throw Error("Expected [MIDI, seconds, IPA]");
    const [pitch, dur, text, speech] = row;
    if (!Number.isFinite(dur) || dur <= 0 || t + dur > lead + 600.00001)
      throw Error("Invalid duration or score over ten minutes");
    if (pitch === null && text === "" && row.length === 3) {
      last = undefined;
      t += dur;
      continue;
    }
    if (
      !Number.isFinite(pitch) ||
      pitch < 36 ||
      pitch > 84 ||
      dur < (spoken ? 0.025 : 0.04) ||
      dur > 12 ||
      typeof text !== "string" ||
      text.length > 40
    )
      throw Error("Invalid sung note");
    if (
      spoken &&
      (text === "-" ||
        !speech ||
        !Array.isArray(speech.pitch) ||
        speech.pitch.length !== 3 ||
        !Array.from(speech.pitch).every(
          (x) => Number.isFinite(x) && x >= 36 && x <= 84,
        ) ||
        ![speech.onset, speech.coda, speech.gain].every(
          (x) => Number.isFinite(x) && x >= 0,
        ) ||
        speech.onset + speech.coda > dur - 0.015 ||
        speech.gain > 2)
    )
      throw Error("Invalid speech gesture");
    if (text === "-") {
      if (!last) throw Error("A hold needs a preceding vowel");
      last.end = t + dur;
      last.final = dur;
    } else {
      const g = {
        ...syllable(text),
        start: t,
        end: t + dur,
        final: dur,
        attack: !last,
      };
      if (
        spoken &&
        (Boolean(g.onset.length) !== Boolean(speech.onset) ||
          Boolean(g.coda.length) !== Boolean(speech.coda))
      )
        throw Error("Speech boundaries disagree with IPA");
      g.pre = spoken ? 0 : Math.min(0.18, total(g.onset));
      if (spoken) g.speech = speech;
      groups.push(g);
      last = g;
    }
    notes.push({
      pitch,
      start: t,
      end: t + dur,
      hold: text === "-",
      group: last,
      ...(spoken ? { speech } : {}),
    });
    t += dur;
  }
  if (!groups.length) throw Error("The score needs a sung note");
  // With no pre-roll, spend up to one third of the opening note on
  // consonants. Leave the pitch grid and subsequent onsets untouched.
  const first = groups[0];
  if (first.pre > first.start) {
    first.pre = Math.min(
      first.pre,
      first.start + (notes[0].end - first.start) / 3,
    );
    first.start = first.pre;
    first.final = Math.min(first.final, first.end - first.start);
  }
  for (const [i, g] of groups.entries()) {
    const next = groups[i + 1];
    const rest = next ? next.start - g.end : Infinity;
    const available = 0.63 * g.final;
    const tail = spoken ? g.speech.coda : total(g.coda);
    const overlap = next ? Math.max(0, next.pre - rest) : 0;
    const scale = spoken ? 1 : Math.min(1, available / (tail + overlap || 1));
    if (next && overlap > 0) next.pre = rest + overlap * scale;
    g.begin = g.start - g.pre;
    g.finish = g.end - overlap * scale;
    if (spoken) {
      g.pre = g.speech.onset;
      g.start += g.pre;
    }
    g.release = !next || next.attack;
    const add = (start, end, symbol, formants, voice, noise, flags) => {
      if (end > start)
        phones.push({
          start,
          end,
          symbol,
          formants,
          voice,
          noise,
          nasal: false,
          burst: false,
          group: g,
          ...flags,
        });
    };
    const end = g.finish - tail * scale;
    if (syllabics.includes(g.nucleus)) {
      const c = g.nucleus[0];
      const target = sonorant[c];
      consonants(add, g.onset, g.begin, g.pre, target);
      add(g.start, end, c, target, c === "l" ? 0.86 : 0.73, undefined, {
        syllabic: true,
        nasal: c !== "l",
      });
      consonants(add, g.coda, end, tail * scale, target);
      continue;
    }
    const [a, b] = g.nucleus;
    const slide = !b
      ? 0
      : spoken
        ? (end - g.start) * 0.42
        : Math.min(0.19, (end - (g.end - g.final)) * 0.43);
    consonants(add, g.onset, g.begin, g.pre, vowel[a]);
    const flags = g.nasal ? { nasal: true } : undefined;
    add(g.start, end - slide, a, vowel[a], 1, undefined, flags);
    if (b) add(end - slide, end, b, vowel[b], 0.83, undefined, flags);
    consonants(add, g.coda, end, tail * scale, vowel[b || a]);
  }
  contacts(phones);
  return { notes, phones, seconds: t, lead };
}

// A dry take starts at frame zero. Resample the rounded source length
// exactly once. Round each absolute boundary separately to avoid drift.
export function timeline(line, { lead = 0.2, sampleRate = 24000 } = {}) {
  if (!Number.isFinite(sampleRate) || sampleRate < 8000 || sampleRate > 192000)
    throw RangeError("Use a sample rate from 8000 through 192000 Hz.");
  const score = plan(line, lead);
  const frames = Math.round(
    (Math.round(score.seconds * 24000) * sampleRate) / 24000,
  );
  const boundary = (t) =>
    Math.min(frames, Math.max(0, Math.round(t * sampleRate)));
  const phones = score.phones
    .map(({ symbol, start, end, burst }) => {
      const startFrame = boundary(start),
        endFrame = boundary(end);
      return {
        ipa: symbol,
        startFrame,
        endFrame,
        start: startFrame / sampleRate,
        end: endFrame / sampleRate,
        burst,
      };
    })
    .filter((p) => p.startFrame < p.endFrame);
  const sounds = phones.map(({ start, end, ipa }) => [start, end, ipa]);
  function phoneAt(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return null;
    let lo = 0,
      hi = phones.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (phones[mid].end <= seconds) lo = mid + 1;
      else hi = mid;
    }
    const phone = phones[lo];
    return phone && seconds >= phone.start ? phone : null;
  }
  return {
    frames,
    duration: frames / sampleRate,
    sampleRate,
    phones,
    sounds,
    phoneAt,
  };
}
