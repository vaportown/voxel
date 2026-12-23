// Test whether removing fractional partials preserves more of the vowel than
// rebuilding its spectrum. The baseline and clock come from the singing lab.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { speech } from "../speech.mjs";
import { rate } from "../singer.mjs";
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

function fade(x) {
  const u = Math.min(1, Math.max(0, x));
  return u * u * (3 - 2 * u);
}

export const filters = {
  thirdNotch: { harmonics: 3, halves: false },
  lowNotch: { harmonics: 3, halves: true },
  wideNotch: { harmonics: 6, halves: true },
};

export function panelFilters(split = "lyric") {
  const { lowNotch } = filters;
  if (split === "lyric") return filters;
  if (split === "lyric-confirm") return { lowNotch };
  // Test the depth selected on the bass panel against its original baseline.
  const fullDepth = { ...lowNotch, lowDepth: 1 };
  if (split === "lyric-range" || split === "lyric-landing") return { lowNotch, fullDepth };
  if (split === "lyric-bass") return {
    lowNotch,
    halfDepth: { ...lowNotch, lowDepth: .5 },
    fullDepth,
  };
  throw Error("Unknown lyric panel");
}

// Six oscillator cycles put integer harmonics, half offsets, and both
// third offsets in separate Fourier bins. Integrate in cycles so a glide
// keeps the same bins. Hann synthesis at a three-cycle hop sums to unity.
export function subtract(pcm, cycles, groups, { harmonics, halves, lowDepth = 0 }) {
  if (cycles.length !== pcm.length + 1) throw Error("Missing oscillator samples");
  const out = pcm.slice(), correction = new Float64Array(pcm.length);
  const bins = [];
  for (let k = 0; k < harmonics; k++) {
    bins.push(6*k + 2, 6*k + 4);
    if (halves) bins.push(6*k + 3);
  }
  for (const { start, end, notes } of groups.values()) {
    if (!notes.length) continue;
    const first = Math.ceil((start + .03) * rate), last = Math.floor((end - .03) * rate);
    let left = first, right = first;
    for (let origin = cycles[first]; origin + 6 <= cycles[last]; origin += 3) {
      while (cycles[left + 1] <= origin) left++;
      while (cycles[right] < origin + 6) right++;
      if (!lowDepth && 6 * rate / (right - left) < 250) continue;
      const x = new Float64Array(bins.length), y = new Float64Array(bins.length);
      for (let i = left; i < right; i++) {
        const width = Math.min(cycles[i+1], origin + 6) - Math.max(cycles[i], origin);
        const value = pcm[i] * width / 3;
        const angle = Math.PI / 3 * (cycles[i+1] - origin);
        for (let j = 0; j < bins.length; j++) {
          x[j] += value * Math.cos(bins[j] * angle);
          y[j] += value * Math.sin(bins[j] * angle);
        }
      }
      for (let i = left; i < right; i++) {
        const angle = Math.PI / 3 * Math.min(6, cycles[i+1] - origin);
        let residue = 0;
        for (let j = 0; j < bins.length; j++)
          residue += x[j] * Math.cos(bins[j] * angle) + y[j] * Math.sin(bins[j] * angle);
        correction[i] += .5 * (1 - Math.cos(angle)) * residue;
      }
    }
    let peak = 0, before = 0, after = 0;
    for (let i = first; i < last; i++) {
      const hz = (cycles[i+120] - cycles[i-120]) * rate / 240;
      // Raise the floor of the original fade while keeping full depth above 320 Hz.
      const depth = lowDepth + (1 - lowDepth) * fade((hz - 260) / 60);
      out[i] -= depth * correction[i];
      peak = Math.max(peak, Math.abs(out[i]));
    }
    // Match sustained power across each nucleus, including its tied notes.
    for (const { windows } of notes) {
      for (const at of windows) {
        for (let i = at; i < at + 960; i++) {
          before += pcm[i] ** 2;
          after += out[i] ** 2;
        }
      }
    }
    if (!(before > 0 && after > 0)) throw Error("Missing vowel energy");
    const gain = Math.min(1 / peak, Math.sqrt(before / after));
    for (let i = first; i < last; i++) {
      const distance = Math.min(i / rate - start, end - i / rate);
      out[i] = pcm[i] + fade((distance - .03) / .03) * (gain * out[i] - pcm[i]);
    }
  }
  return out;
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
