import { Singer, rate } from "../singer.mjs";
import { nuclei } from "./lab-song.mjs";

function sample(pcm, t) {
  const i = Math.floor(t);
  return pcm[i] + (t - i) * (pcm[i + 1] - pcm[i]);
}

// Replay Singer's control clock to follow glides and vibrato without
// following jitter or inferring the period from the filtered signal.
export function protect(line, pcm) {
  const clock = new Singer(line);
  if (clock.spoken || pcm.length !== clock.frames || !pcm.every((x) => Math.abs(x) <= 1))
    throw Error("Expected matching normalized singing audio");
  const out = new Float32Array(pcm);
  const periods = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    if (i % 60 === 0) {
      clock.position = i;
      clock.update(i / rate);
    }
    clock.inc += clock.df;
    periods[i] = 1 / clock.inc;
  }
  for (const { start, end, notes } of nuclei(clock.score).values()) {
    if (!notes.length) continue;
    const first = Math.ceil((start + 0.03) * rate);
    const last = Math.floor((end - 0.03) * rate);
    let peak = 0;
    // The symmetric FIR has unit response on harmonics and a null at
    // each odd half-harmonic. Fractional taps keep the center aligned.
    for (let i = first; i < last; i++) {
      const d = periods[i];
      out[i] = 0.5 * pcm[i] + 0.25 * (sample(pcm, i - d) + sample(pcm, i + d));
      peak = Math.max(peak, Math.abs(out[i]));
    }
    let before = 0, after = 0;
    for (const { windows } of notes)
      for (const at of windows)
        for (let i = at; i < at + 0.04 * rate; i++) {
          before += pcm[i] ** 2;
          after += out[i] ** 2;
        }
    const gain = after ? Math.min(Math.sqrt(before / after), 1 / peak) : 1;
    for (let i = first; i < last; i++) {
      const edge = Math.min(i / rate - start, end - i / rate);
      const u = Math.max(0, Math.min(1, (edge - 0.03) / 0.03));
      out[i] = pcm[i] + u * u * (3 - 2 * u) * (gain * out[i] - pcm[i]);
    }
  }
  return out;
}
