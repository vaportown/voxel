// Both choices in every word pair, using the listening page's original
// settings. No punctuation, neighboring words, or speaker prompt.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { corePairs, stimulus } from "../contrasts.mjs";
import { renderVoice } from "../voice.mjs";

const work = process.argv[2];
mkdirSync(work, { recursive: true });
const conditions = [
  { mode: "speech", filter: "dry" },
  { mode: "speech", filter: "speech" },
  ...[60, 67].flatMap((pitch) =>
    ["dry", "speech", "sung"].map((filter) => ({
      mode: "singing",
      pitch,
      filter,
    })),
  ),
];
const pairs = corePairs.map((pair) => pair.map(([word]) => word));
const settings = conditions.map(({ mode, filter, pitch }) =>
  [mode, filter, pitch].filter(Boolean).join("-"),
);
let i = 0;
for (const condition of conditions) {
  for (const pair of corePairs) {
    const takes = pair.map(([, ipa]) =>
      renderVoice(...stimulus(ipa, condition)),
    );
    if (
      takes[0].length === takes[1].length &&
      takes[0].every((x, j) => x === takes[1][j])
    )
      throw Error("Both alternatives produced the same audio");
    for (const pcm of takes) {
      if (
        !pcm.every((x) => Number.isFinite(x) && Math.abs(x) <= 1) ||
        !pcm.some((x) => Math.abs(x) > 0.001)
      )
        throw Error("Expected finite, audible mono PCM");
      writeFileSync(join(work, "choice-" + i++ + ".f32"), pcm, { flag: "wx" });
    }
  }
}
writeFileSync(join(work, "pairs.json"), JSON.stringify({ settings, pairs }), {
  flag: "wx",
});
console.log(i, "clips for", settings.length, "settings");
