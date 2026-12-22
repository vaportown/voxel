import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { Singer, rate } from "../../singer.mjs";
import { wav } from "../../wav.mjs";

// Synthetic offbeat times in ms from each beat. These fixtures deliberately
// preserve a four-beat pattern across tempos, with a few ms of jitter.
const taps120 = [[290, 320, 270, 305], [296, 318, 272, 303]];
const references = { 90: [393, 422, 360, 404, 388, 426], 150: [236, 254, 218, 241, 233, 257] };
const beatMs = bpm => 60000 / bpm;
const mean = values => values.reduce((a, b) => a + b) / values.length;
const offsets = taps120[0].map((_, i) => mean(taps120.map(bar => bar[i])));
const fractions = offsets.map(ms => ms / beatMs(120));

export function timing(bpm) {
  const beat = beatMs(bpm);
  const reference = references[bpm];
  if (!reference) throw Error("Expected 90 or 150 BPM");
  const mae = predict => mean(reference.map((ms, i) => Math.abs(ms - predict(i))));
  return {
    straight: mae(() => beat / 2),
    fixedMs: mae(i => offsets[i % 4]),
    globalSwing: mae(() => mean(fractions) * beat),
    edited: mae(i => fractions[i % 4] * beat),
  };
}

export function performanceScore(notes, bpm, edited) {
  if (!Array.isArray(notes) || notes.length !== 12 ||
      !Array.from(notes).every(n => Number.isInteger(n) && n >= 48 && n <= 80))
    throw Error("Expected 12 MIDI notes from 48 to 80");
  if (![90, 150].includes(bpm)) throw Error("Expected 90 or 150 BPM");
  const lead = 0.2;
  const beat = rate * 60 / bpm;
  const frames = Array.from({ length: 13 }, (_, i) => {
    const b = Math.floor(i / 2);
    const swing = edited ? fractions[b % 4] : 0.5;
    return Math.round(lead * rate + beat * (b + (i % 2) * swing));
  });
  const line = notes.map((n, i) => [n, (frames[i + 1] - frames[i]) / rate, "lɑ"]);
  const singer = new Singer(line, { lead });
  // Consonants anticipate each beat. Align the keys to vowel targets.
  const vocalFrames = singer.score.notes.map(n => Math.round(n.group.start * rate));
  vocalFrames.push(singer.frames);
  if (frames.some((f, i) => f !== vocalFrames[i])) throw Error("Voice and keys drifted");
  return { frames, line, singer };
}

export function perform(notes, output) {
  for (const bpm of [90, 150]) {
    for (const mode of ["straight", "edited"]) {
      const { frames, line, singer } = performanceScore(notes, bpm, mode === "edited");
      const voice = new Float32Array(singer.frames);
      const keys = new Float32Array(singer.frames);
      singer.read(voice);
      line.forEach(([pitch], i) => {
        const hz = 440 * 2 ** ((pitch - 69) / 12);
        for (let j = frames[i]; j < frames[i + 1]; j++) {
          const t = (j - frames[i]) / rate;
          const fade = Math.min(1, t * 200, (frames[i + 1] - j) * 100 / rate);
          keys[j] = 0.4 * Math.sin(2 * Math.PI * hz * t) * Math.exp(-9 * t) * fade;
        }
      });
      for (const [part, pcm] of Object.entries({ voice, keys })) {
        if (pcm.some(x => Math.abs(x) >= 1) || !pcm.some(x => Math.abs(x) > 0.001))
          throw Error("Clipped or silent performance");
        writeFileSync(join(output, `timing-${bpm}-${mode}-${part}.wav`), wav(pcm));
      }
    }
  }
  return { source: "synthetic taps at 120 BPM", fractions, offbeatMAEMs: { 90: timing(90), 150: timing(150) } };
}
