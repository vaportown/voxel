import { readFileSync } from "node:fs";

const pairs = [
  ["p", "b"], ["t", "d"], ["k", "ɡ"], ["f", "v"],
  ["s", "z"], ["ʃ", "ʒ"], ["θ", "ð"], ["tʃ", "dʒ"],
];
const vowels = ["i", "ɛ", "æ", "ɑ", "ʌ", "u"];
const starts = [
  "pl bl kl ɡl fl sl pɹ bɹ tɹ dɹ kɹ ɡɹ fɹ θɹ ʃɹ",
  "sp st sk sn sm sw tw kw dw spl stɹ skɹ skw spɹ pj",
].join(" ").split(" ");
const ends = [
  "mp nt ŋk nd st sk sp ft pt kt ks ts dz ps ns",
  "nz ld lt lp lk lm ɹt ɹd ɹk ɹs ntʃ ndʒ kst mpt sts",
].join(" ").split(" ");

// Keep the two sides of a voicing contrast in the same vowel environments.
// A dot inside a slash pair gives the teacher an uninterrupted word.
function* contexts() {
  for (let i = 0; i < vowels.length; i++) {
    const [a, b, c, d, e, f] = vowels.map((_, j) => vowels[(i + j) % 6]);
    for (const pair of pairs) {
      const [x, y] = i % 2 ? [pair[1], pair[0]] : pair;
      yield [x + a, y + a, "ˈ" + b + "." + y + "ə", "ˈ" + b + "." + x + "ə", c + x, c + y];
    }
    // Include nasal, liquid, and glide transitions. Keep /ŋ/ in the coda.
    yield ["h" + a, "ˈ" + b + ".mə", "n" + c + "ŋ", "ˈ" + d + ".lə", "w" + e + "m", "j" + f + "n"];
    yield ["ɹ" + c, "ˈ" + e + ".nə", "l" + f + "ŋ", "ˈ" + a + ".ɹə", "m" + b + "l", "n" + d + "m"];

    // Release each stop into a vowel, friction, a different closure, and silence.
    const stop = "pbtdkɡ"[i];
    const next = "tdkɡpb"[i];
    for (const [v, w, air] of [[a, b, "f"], [c, d, "s"], [e, f, "ʃ"]])
      yield [v + stop, w + stop, air + w + stop, next + v, stop + w + stop];
  }

  // Alternate complex onsets and codas. Two rotations keep the cluster
  // inventory balanced without combining two large clusters in one syllable.
  for (let i = 0; i < 2; i++) {
    const words = [];
    for (let j = 0; j < starts.length; j++) {
      words.push(starts[j] + vowels[(3 * i + j) % 6]);
      words.push(vowels[(2 * i + j + 3) % 6] + ends[(j + i * 5) % ends.length]);
    }
    for (let j = 0; j < words.length; j += 6) yield words.slice(j, j + 6);
  }
}

export function coverage() {
  const lines = JSON.parse(readFileSync(new URL("contact-lines.json", import.meta.url)));
  const drills = Array.from(contexts(), (words) => ({
    text: words.map((word) => "/" + word + "/").join(" ") + ".",
  }));
  return [...lines, ...drills].map(({ text }) => ({ text, split: "train" }));
}
