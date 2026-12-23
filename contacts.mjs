import { vowel } from "./plan.mjs";

export const contactDimensions = 64;
const stops = "ptkbdɡ";
const voiced = (s) => !"ptkfsʃθhʔ".includes(s);
const nucleus = (p) => p.syllabic || p.symbol in vowel;
const places = ["pbmw", "fv", "θð", "tdɾsznl", "ʃʒɹj", "kɡŋw", "hʔ"];
const near = (d, span = 0.06) => Math.max(0, 1 - d / span);

// 0 vowel, 1/2 closure, 3/4 burst (voiceless then voiced), 5 sibilant,
// 6 other friction, 7 nasal, 8 liquid, 9 glide. A voiced stop's release
// can have zero periodic energy, so use the symbol for its voicing class.
function manner({ symbol: s, burst }) {
  if (s in vowel) return 0;
  if (stops.includes(s) || "ɾʔ".includes(s))
    return (burst ? 3 : 1) + Number(voiced(s));
  if ("szʃʒ".includes(s)) return 5;
  if ("fvθðh".includes(s)) return 6;
  if ("mnŋ".includes(s)) return 7;
  return "lɹ".includes(s) ? 8 : 9;
}

// Integrate each class on both sides of a frame. A 5 ms time constant
// puts 95% of the weight inside each half of the 30 ms analysis window.
// Even a burst between frame centres contributes in proportion to its span.
function history(phones, step) {
  const edges = new Float32Array(10 * phones.length);
  for (let i = step > 0 ? 0 : phones.length - 1; phones[i]; i += step) {
    const j = i + step;
    if (!(step > 0 ? phones[i] : phones[j])?.linked) continue;
    const p = phones[i];
    integrate(edges, j * 10, edges, i, p, p.end - p.start);
  }
  return edges;
}

function integrate(x, offset, edges, i, p, duration) {
  const weight = Math.exp(-duration / 0.005);
  for (let k = 0; k < 10; k++) x[offset + k] = weight * edges[10 * i + k];
  x[offset + manner(p)] += 1 - weight;
}

// Each neighbour contributes six manner channels, seven places, signed
// voicing, and two normalized vowel targets. /w/ has two constrictions.
function neighbor(x, base, p, amount) {
  if (!amount) return;
  const s = p.symbol;
  if (s in vowel) {
    x[base + 14] = (amount * vowel[s][0]) / 900;
    x[base + 15] = (amount * vowel[s][1]) / 2500;
  } else {
    x[base + Math.max(0, manner(p) - 4)] = amount;
    for (const [k, place] of places.entries())
      if (place.includes(s)) x[base + 6 + k] = amount;
  }
  x[base + 13] = voiced(s) ? amount : -amount;
}

function cluster(x, left, right, amount) {
  if (nucleus(left) || nucleus(right)) return;
  const a = left.symbol,
    b = right.symbol;
  if (places.some((place) => place.includes(a) && place.includes(b)))
    x[58] = Math.max(x[58], amount);
  if (voiced(a) !== voiced(b)) x[59] = Math.max(x[59], amount);
  if (left.group !== right.group) x[60] = Math.max(x[60], amount);
  if (left.burst && manner(right) === 5) x[61] = Math.max(x[61], amount);
}

function release(x, burst, t) {
  const d = t - burst.start;
  const peak = near(Math.abs(d), 0.008);
  const weight = near(Math.abs(d), d < 0 ? 0.015 : 0.035);
  if (d < 0) x[52] = Math.max(x[52], weight);
  x[53] = Math.max(x[53], peak);
  if (d >= 0) x[54] = Math.max(x[54], weight);
  if (!burst.linked) x[55] = Math.max(x[55], weight);
  if (burst.aspirated) x[56] = Math.max(x[56], weight);
  if (burst.damped) x[57] = Math.max(x[57], weight);
}

// Query in increasing score time. Only the planned phones supply context.
export function contactFeatures(phones) {
  const past = history(phones, 1);
  const future = history(phones, -1);
  let i = 0;
  return (t) => {
    const x = new Float32Array(contactDimensions);
    while (i < phones.length && phones[i].end <= t) i++;
    const p = phones[i];
    if (!p || t < p.start) return x;
    integrate(x, 0, past, i, p, t - p.start);
    integrate(x, 10, future, i, p, p.end - t);

    // Treat the two phases of a stop as one contact. Keep repeated
    // consonants in successive syllables as separate gestures.
    const first = p.burst && phones[i - 1]?.linked ? i - 1 : i;
    const last = p.linked && phones[i + 1]?.burst ? i + 1 : i;
    const a = phones[first],
      b = phones[last];
    const left = phones[first - 1];
    if (left?.linked) {
      const amount = near(t - a.start);
      neighbor(x, 20, left, amount);
      cluster(x, left, a, amount);
      if (left.burst) release(x, left, t);
    }
    if (b.burst) release(x, b, t);
    const right = phones[last + 1];
    if (b.linked && right) {
      const amount = near(b.end - t);
      neighbor(x, 36, right, amount);
      cluster(x, b, right, amount);
      if (right.linked && phones[last + 2]?.burst)
        release(x, phones[last + 2], t);
    } else if (!nucleus(b)) {
      x[voiced(b.symbol) ? 63 : 62] = near(b.end - t);
    }
    return x;
  };
}
