// Shape an English /p/ separately from the surrounding voiced carrier.
// A broad, brief release is the cue. Keep the narrower tongue-back
// resonance of /k/ in the model output. All times are on the 24 kHz clock.
const rate = 24000;
function band(center, width) {
  const r = Math.exp(-Math.PI * width / rate);
  const a = 2 * r * Math.cos(2 * Math.PI * center / rate);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  return x => {
    const y = a * y1 - r * r * y2 + (1 - r) * (x - x2);
    y2 = y1;
    y1 = y;
    x2 = x1;
    x1 = x;
    return y;
  };
}

// Apply once to a 24 kHz mono speech render, in place. Use the same
// plan (including its lead) as the input to keep the boundaries aligned.
export function shapeLipReleases(pcm, { phones }) {
  const sample = time => Math.max(0, Math.min(pcm.length, Math.ceil(time * rate)));
  for (const [i, p] of phones.entries()) {
    const group = p.group;
    if (!p.burst || p.symbol !== "p" || !group.speech) continue;
    const closure = phones[i - 1];
    if (closure?.symbol !== "p" || closure.group !== group || closure.burst) continue;
    const onset = p.start < group.start;
    // A pause already separates the first consonant. Preserve /sp/.
    if (onset && (group.attack || phones[i - 2]?.symbol === "s")) continue;
    const first = sample(group.start);
    const last = sample(group.finish - group.speech.coda);
    if (last - first < 240) continue;
    const stop = sample(p.end);
    const release = sample(p.start);
    const start = release + Math.round((stop - release) * (onset ? .15 : .12));
    const n = Math.min(stop - start, 504);
    if (n < 90) continue;

    let mean = 0;
    for (let j = first; j < last; j++) mean += pcm[j] ** 2;
    mean = Math.min(.02, mean / (last - first));
    if (mean < 1e-9) continue;

    // A final stop that reaches the target on its own needs no extra noise.
    // Fade in the correction over the first 3 dB of missing release power.
    const target = mean * 10 ** ((onset ? -21 : -22) / 10);
    let amount = 1;
    if (!onset) {
      let observed = 0;
      for (let j = release; j < stop; j++) observed += pcm[j] ** 2;
      const ratio = observed / ((stop - release) * target);
      if (ratio >= 1) continue;
      amount = Math.min(1, 2 * (1 - ratio));
    }
    // Diffuse release with a short decay, bounded by the vowel level.
    const air = onset ? band(4200, 2200) : band(4400, 1900);
    const decay = onset ? 120 : 144;
    const noise = new Float32Array(n);
    let seed = 153, energy = 0;
    for (let j = 0; j < n; j++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
      const x = seed / 2147483648;
      const fade = Math.min(1, j / 20, (n - 1 - j) / 56);
      noise[j] = (air(x) + .08 * x) * fade * Math.exp(-j / decay);
      energy += noise[j] ** 2;
    }
    const level = Math.sqrt(target / (energy / n));
    // The fade spans the late closure and release only. The vowel
    // itself and the next consonant stay outside the filter state.
    const from = Math.max(sample(closure.start), start - 312);
    const middle = band(onset ? 1650 : 1850, 2500);
    const cut = onset ? .85 : .9;
    const trim = onset ? .12 : .07;
    for (let k = from; k < stop; k++) {
      const x = pcm[k], j = k - start;
      const w = Math.min(1, (k - from) / 130, (stop - 1 - k) / 180);
      const dry = x - w * (cut * middle(x) + trim * x);
      const y = j >= 0 && j < n ? dry + level * noise[j] : dry;
      pcm[k] = Math.max(-1, Math.min(1, x + amount * (y - x)));
    }
  }
}
