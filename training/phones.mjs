// Generate the phoneme string and index its components before asking Kokoro
// for durations. Syllables inside a word have no separating space.
import { tokenize } from "../english.mjs";
import { rhythmFeatures } from "../prosody.mjs";
import { syllable } from "../plan.mjs";
const vowels = {
  aɪ: "I",
  aʊ: "W",
  eɪ: "A",
  oʊ: "Q",
  ɔɪ: "Y",
  ɑ: "ɑː",
  ɔ: "ɔː",
  i: "iː",
  u: "uː",
  ɝ: "ɜː",
  ɚ: "ə",
  æ: "a",
  a: "ɑ",
};
const consonants = (phones) =>
  phones.join("").replaceAll("tʃ", "ʧ").replaceAll("dʒ", "ʤ");
export function prepare({ text, split, lexicon }) {
  const tokens = tokenize(text, lexicon ? new Map(lexicon) : null);
  const mark = tokens.pop()?.pause;
  if (!mark || !tokens.length || tokens.some((t) => t.guessed || t.pause))
    throw Error("Expected one dictionary-covered sentence per row");
  let input = "";
  const segments = tokens.map((t, i) => {
    const { onset, nucleus, coda } = syllable(t.ipa);
    const stress = t.stress === 1 ? "ˈ" : t.stress === 2 ? "ˌ" : "";
    const group = [
      consonants(onset),
      stress + (vowels[nucleus] ?? nucleus),
      consonants(coda),
    ];
    if (i && !t.continuation) input += " ";
    const start = input.length;
    const edges = [start];
    for (const part of group) {
      input += part;
      edges.push(input.length);
    }
    return { edges, features: rhythmFeatures(tokens, i) };
  });
  const row = { text, split, input: input + mark, segments, tokens, mark };
  if (lexicon) row.lexicon = lexicon;
  return row;
}
