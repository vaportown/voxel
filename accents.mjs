import { syllabics, syllable } from "./plan.mjs";

// Selected BATH, LOT, and CLOTH words. A spelling match alone is
// insufficient because a dictionary entry may already use another vowel.
const bath = new Set(
  ("after afternoon ask bath baths brass can't class dance fast " +
    "glass glasses last pass past path staff").split(" "),
);
const lot = new Set(
  ("box clock cloth coffee dog dogs fox hot lock lot moth not on pot " +
    "rock shop soft song songs stop top voxel want watch").split(" "),
);
const beforeR = { ɑ: "ɑː", ɔ: "ɔː", ɪ: "ɪə", ɛ: "ɛə", ʊ: "ʊə" };

function british(word, vowel, end, next) {
  const link = next?.onset.length === 0 && !syllabics.includes(next.nucleus);
  if (vowel === "ɚ" || vowel === "ɝ") {
    if (!end && link) return vowel === "ɚ" ? "əɹ" : "ɝ";
    return (vowel === "ɚ" ? "ə" : "ɜː") + end;
  }
  if (end.startsWith("ɹ")) {
    vowel = beforeR[vowel] ?? vowel;
    if (end.length > 1 || !link) end = end.slice(1);
  }
  if (vowel === "æ" && bath.has(word)) vowel = "ɑː";
  if ((vowel === "ɑ" || vowel === "ɔ") && lot.has(word)) vowel = "ɒ";
  return vowel + end;
}

// A dictionary can attach the stop to either side of a syllable
// boundary. Keep it on that side so note and stress indices stay fixed.
function american(tokens, parts, i) {
  const part = parts[i];
  let { nucleus } = part;
  let start = part.onset.join("");
  let end = part.coda.join("");
  const { continuation, stress } = tokens[i];
  if (
    continuation &&
    stress === 0 &&
    tokens[i - 1]?.stress > 0 &&
    !parts[i - 1].coda.length &&
    /^[td]$/.test(start)
  )
    start = "ɾ";
  if (
    stress > 0 &&
    tokens[i + 1]?.stress === 0 &&
    !parts[i + 1].onset.length &&
    /^[td]$/.test(end)
  )
    end = "ɾ";
  if (nucleus.length === 1 && /^[mnŋ]/.test(end)) nucleus += "\u0303";
  return start + nucleus + end;
}

// Pauses separate phrases. A tied note is part of the same syllable,
// so the score parser supplies one entry per lyric plus the rests.
export function applyAccent(tokens, accent) {
  if (accent === "default") return tokens;
  if (accent !== "us" && accent !== "gb")
    throw Error("Accent must be default, us, or gb.");
  const parts = tokens.map((token) => token.ipa && syllable(token.ipa));
  return tokens.map((token, i) => {
    const part = parts[i];
    if (!part || token.word.startsWith("/")) return token;
    if (accent === "us") return { ...token, ipa: american(tokens, parts, i) };
    const word = token.word.replace(/\(\d+\)$/, "");
    const ipa =
      part.onset.join("") +
      british(word, part.nucleus, part.coda.join(""), parts[i + 1]);
    return { ...token, ipa };
  });
}
