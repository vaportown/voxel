// Test whether removing fractional partials preserves more of the vowel than
// rebuilding its spectrum. The baseline and clock come from the singing lab.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { speech } from "../speech.mjs";
import { fullDepth, lowNotch, subtract } from "../singing-core.mjs";
import { singVariants, songMetrics } from "./lab-song.mjs";
import { correct, measure } from "./phase-song.mjs";

const lyrics = [
  "Sing to the morning sun.",
  "The sky will shine tonight.",
  "Can you sing my name?",
  "They hear the last train.",
  "Two lights over the water.",
  "Take us home before morning.",
  "When did you stop singing?",
  "A new voice in the room.",
  "We love the evening music.",
  "Hear my guitar tonight.",
  "Dream of another world.",
  "Come watch the moon with me.",
];

const confirmation = [
  "Leave the window open tonight.",
  "Will our words sound different?",
  "I love that little room.",
  "We sing outside at night.",
  "Love keeps the music bright.",
  "Listen to my first song.",
  "Where did the lights go?",
  "An evening by the water.",
  "She left her blue guitar.",
  "Our dream is almost over.",
  "The train came home at noon.",
  "Our love is music.",
];

const bass = [
  "What was your first song?",
  "My world is shining tonight.",
  "You sound like my sister.",
  "I see our morning train.",
  "Do you love the ocean?",
  "Your voice can bring peace.",
  "The night was almost over.",
  "Who left my door open?",
  "That guitar is mine tonight.",
  "Bright lights outside my window.",
  "Please sing that song again.",
  "Let us dream of music.",
];

const range = [
  "At noon we left home.",
  "Did she hear my music?",
  "Another voice can sing tonight.",
  "Love is an open door.",
  "Bring your music home today.",
  "Morning feels like another dream.",
  "My sister came over tonight.",
  "Anyone can dream of home.",
  "Come hear my little song.",
  "Who will sing before me?",
  "Two bright lights are shining.",
  "Does your guitar sound different?",
];

// Each line supplies three onsets. Across the panel, each of the six
// English sonorants that start syllables occurs six times before a vowel.
const landing = [
  "You left me in peace.",
  "We dream of peace tonight.",
  "They sing your name in mine.",
  "Will the train leave today?",
  "Come sing with your friend.",
  "New light on the moon.",
  "My first dream of night.",
  "Would you sing a little?",
  "My dream was a song.",
  "Can you see the new light?",
  "No song was just mine.",
  "Your room is so blue.",
];

const panels = {
  lyric: { texts: lyrics, tune: [0, 3, 7, 9, 5, 2, 3, 0], tie: -3 },
  "lyric-confirm": { texts: confirmation, tune: [0, 2, 5, 9, 7, 4, 2, 0], tie: 2 },
  "lyric-bass": { texts: bass, tune: [0, 5, 3, 2, 4, 0, 2, 4], tie: 1 },
  "lyric-range": { texts: range, tune: [0, 4, 7, 2, 6, 3, 5, 2], tie: -2 },
  "lyric-landing": { texts: landing, tune: [0, 7, 4, 5, 2, 3, 0, 2], tie: 3 },
};

export function grid(split = "lyric") {
  if (!Object.hasOwn(panels, split)) throw Error("Unknown lyric panel");
  const { texts, tune, tie } = panels[split];
  const rows = [];
  for (const pitch of [53, 65]) {
    for (const ms of [300, 500]) {
      for (const text of texts) {
        const score = speech(text);
        if (score.guesses.length) throw Error("Missing pronunciation for " + score.guesses);
        const line = score.line.map(([, , ipa], j) => [pitch + tune[j % tune.length], ms / 1000, ipa]);
        line.push([line.at(-1)[0] + tie, .7 * ms / 1000, "-"]);
        rows.push({ text, pitch, ms, line });
      }
    }
  }
  return rows;
}

export { subtract };

export const filters = {
  thirdNotch: { harmonics: 3, halves: false },
  lowNotch,
  wideNotch: { harmonics: 6, halves: true },
};

export function panelFilters(split = "lyric") {
  if (split === "lyric") return filters;
  if (split === "lyric-confirm") return { lowNotch };
  // Test the depth selected on the bass panel against its original baseline.
  if (split === "lyric-range" || split === "lyric-landing") return { lowNotch, fullDepth };
  if (split === "lyric-bass") return {
    lowNotch,
    halfDepth: { ...lowNotch, lowDepth: .5 },
    fullDepth,
  };
  throw Error("Unknown lyric panel");
}

function render(work, split, part) {
  const rows = JSON.parse(readFileSync(join(work, split + ".json")));
  const cases = grid(split), output = {};
  const selected = panelFilters(split);
  const names = ["speechCore", "upper", ...Object.keys(selected)];
  for (let i = Number(part); i < rows.length; i += 4) {
    const { line, text, pitch, ms } = cases[i];
    if (text !== rows[i].text || pitch !== rows[i].pitch || ms !== rows[i].ms)
      throw Error("Unexpected lyric score");
    const { groups, cycles, windows } = measure(line);
    const base = singVariants(line).speechCore;
    const upper = correct(base.pcm, cycles, groups, "upper");
    const metrics = {};
    if (JSON.stringify(rows[i].names) !== JSON.stringify(names)) throw Error("Unexpected lyric voices");
    for (const name of names) {
      const pcm = name === "speechCore" ? base.pcm : name === "upper" ? upper :
        subtract(upper, cycles, groups, selected[name]);
      if (pcm.length !== cycles.length - 1 || !pcm.every(v => Math.abs(v) <= 1))
        throw Error("Invalid lyric render");
      metrics[name] = name === "speechCore" ? base.metrics : songMetrics(line, pcm, groups);
      writeFileSync(join(work, split + "-" + i + "-" + name + ".f32"), pcm);
    }
    output[i] = { samples: upper.length, metrics, windows };
  }
  writeFileSync(join(work, split + "-" + part + "-audio.json"), JSON.stringify(output));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") {
    const split = process.argv[3];
    const rows = grid(split).map(({ text, pitch, ms }, index) => ({ text, pitch, ms, index }));
    console.log(JSON.stringify({ filters: panelFilters(split), rows }));
  } else render(...process.argv.slice(2));
}
