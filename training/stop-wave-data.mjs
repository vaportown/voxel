import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { rate } from "../tract.mjs";
import { analyze } from "../trajectory.mjs";
import { alignment } from "./align-contacts.mjs";
import { nuclei } from "./labial.mjs";
import { prepare } from "./phones.mjs";
import { stops, symbols } from "./stop-wave.mjs";

// "X now.", "Say X.", "Is X in?", and "Why X?" vary position and intonation.
// Reserve the last carrier and its nonce-word consonant for validation.
const contexts = [
  ["train", "n", "_ /naʊ/."],
  ["train", "l", "/seɪ/ _."],
  ["train", "f", "/ɪz/ _ /ɪn/?"],
  ["validation", "m", "/waɪ/ _?"],
];

export function drills() {
  const rows = [];
  for (const [split, c, frame] of contexts) {
    for (const side of ["onset", "coda"]) {
      for (const nucleus of nuclei) {
        for (const stop of symbols) {
          const word = side === "onset"
            ? `/ˈ${stop}${nucleus}.${c}əv/`
            : `/və.ˈ${c}${nucleus}${stop}/`;
          const text = frame.replace("_", word);
          rows.push({ ...prepare({ text, split }), side, nucleus, stop });
        }
      }
    }
  }
  return rows;
}

export function example(row, spans, edges, pcm) {
  const { line, guesses } = speech(row.text);
  if (guesses.length || line.length !== row.tokens.length ||
      line.some((n, j) => n[2] !== row.tokens[j].ipa) || prepare(row).input !== row.input)
    throw Error("Mismatched stop training phones");
  const score = plan(line);
  const events = stops(score);
  if (events.length !== 1 || events[0].stop !== row.stop ||
      events[0].side !== row.side || events[0].nucleus !== row.nucleus)
    throw Error("Expected one matching stop transition");
  const knots = alignment(score, row, spans, edges, analyze(pcm));
  if (knots[0][1] < 0 || knots.at(-1)[1] * rate > pcm.length + 1e-6)
    throw Error("Stop alignment outside teacher audio");
  return { line, score, knots };
}
