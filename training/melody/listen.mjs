import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { perform } from "./performance.mjs";

const output = process.argv[2];
const { freeRuns, summary } = JSON.parse(readFileSync(join(output, "sweep.json"), "utf8"));
const metrics = perform(freeRuns[0], output);
console.log(JSON.stringify(metrics));
writeFileSync(join(output, "timing.json"), JSON.stringify(metrics, null, 2) + "\n");

// Recheck all 15 output classes in a second runtime after binary export.
const data = readFileSync(join(output, "copy.f32"));
if (data.length !== 120) throw Error("Expected 30 float32 coefficients");
for (let step = -7; step <= 7; step++) {
  const scores = Array.from({ length: 15 }, (_, i) =>
    data.readFloatLE(i * 4) * (step / 7) + data.readFloatLE((i + 15) * 4));
  if (scores.indexOf(Math.max(...scores)) !== step + 7)
    throw Error("Programmed output changed the motif prediction");
}

if (process.env.GITHUB_STEP_SUMMARY) {
  const percent = n => (100 * n).toFixed(1) + "%";
  const row = (name, m) =>
    `| ${name} | ${percent(m.exact)} | ${percent(m.changes)} | ${m.semitones.toFixed(2)} |`;
  const table = [
    "## Next note on four held-out tunes",
    "",
    `Validation selected ${summary.winner.variant} (${summary.winner.parameters} parameters) and the ${summary.rule} rule. All neural comparisons use that size.`,
    "",
    "| Predictor | Exact | When pitch changes | Mean error in semitones |",
    "| --- | ---: | ---: | ---: |",
    row(summary.rule + " rule", summary.control),
    ...Object.entries(summary.matchedTest).map(([name, m]) => row(name, m)),
    "",
    `The programmed layer reproduced the motif rule on ${summary.copyPrefixes} prefixes. The motif search runs outside the layer.`,
    "",
    "## Synthetic timing transfer",
    "",
    ...Object.entries(metrics.offbeatMAEMs).map(([bpm, m]) =>
      `- ${bpm} BPM averaged ${m.edited.toFixed(2)} ms off target against ${m.globalSwing.toFixed(2)} ms for a single swing ratio.`),
    "",
    "The melody artifact includes straight and edited WAVs. These measurements cover note and timing targets. Listener preference is untested.",
  ];
  writeFileSync(process.env.GITHUB_STEP_SUMMARY, table.join("\n") + "\n", { flag: "a" });
}
