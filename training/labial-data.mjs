import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { frames } from "../contour.mjs";
import { analyze } from "../trajectory.mjs";
import { alignment, targets } from "./align-contacts.mjs";
import { nuclei } from "./labial.mjs";
import { prepare } from "./phones.mjs";

// Two disyllabic nonce words per prompt. Vary neighbouring sounds and
// sentence position. Reserve the final consonant context for validation.
export function drills() {
  const rows = [];
  for (const [j, c] of ["n", "l", "s", "m"].entries()) {
    for (const [i, v] of nuclei.entries()) {
      const onset = "/ˈp" + v + "." + c + "ə/";
      const coda = "/" + c + "ə.ˈ" + c + nuclei[(i + 4) % nuclei.length] + "p/";
      for (const text of [
        onset + " /ɪz/ " + coda + ".",
        coda + " /ənd/ " + onset + "?",
        "/seɪ/ " + onset + " " + coda + " /tə.ˈdeɪ/.",
        "/ðə/ " + coda + " /wəz/ " + onset + " /ðɛɹ/.",
      ]) rows.push(prepare({ text, split: j === 3 ? "validation" : "train" }));
    }
  }
  return rows;
}

export function example(row, spans, edges, pcm) {
  const { line, guesses } = speech(row.text);
  if (guesses.length || line.length !== row.tokens.length ||
      line.some((n, j) => n[2] !== row.tokens[j].ipa))
    throw Error("Mismatched /p/ training phones");
  const score = plan(line);
  const count = Math.ceil(Math.round(score.seconds * 24000) / 240);
  const inputs = [...frames(line, count, score.lead, score, 4)];
  const spectrum = analyze(pcm);
  const aligned = targets(alignment(score, row, spans, edges, spectrum), spectrum);
  return { score, inputs, targets: inputs.map((x, i) => x && aligned(i * .01)) };
}
