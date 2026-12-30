/** Match consonant bands to their syllable after neural synthesis.
 * Reuse the physical tract's noise and burst. This does not add note events,
 * change their timing, or use data from a recording.
 */
const rate = 24_000;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const smooth = (x) => ((x = clamp(x, 0, 1)), x * x * (3 - 2 * x));
// A second-order Butterworth high pass meters turbulence above 2.6 kHz.
const k = Math.tan((Math.PI * 2600) / rate),
  c = 1 / (1 + Math.SQRT2 * k + k * k);
const a = 2 * (k * k - 1) * c,
  b = (1 - Math.SQRT2 * k + k * k) * c;
function highPass() {
  let x1 = 0,
    x2 = 0,
    y1 = 0,
    y2 = 0;
  return (x) => {
    const y = c * (x - 2 * x1 + x2) - a * y1 - b * y2;
    x2 = x1;
    x1 = x;
    y2 = y1;
    y1 = y;
    return y;
  };
}
// A /p/ release has much of its energy below the turbulence meter.
// Mix back the carrier around the planned lip release frequency. Stop
// at the phone boundary so the filter cannot ring over the vowel.
function lipRelease(y, pcm, from, samples, hz, target, strength) {
  const n = samples.length;
  const w = (2 * Math.PI * hz) / rate;
  const alpha = Math.sin(w) / (2 * 1.3);
  const gain = alpha / (1 + alpha);
  const a = (2 * Math.cos(w)) / (1 + alpha);
  const b = (1 - alpha) / (1 + alpha);
  let x1 = 0,
    x2 = 0,
    y1 = 0,
    y2 = 0,
    power = 0;
  for (let j = 0; j < n; j++) {
    const x = pcm[from + j];
    const v = gain * (x - x2) + a * y1 - b * y2;
    x2 = x1;
    x1 = x;
    y2 = y1;
    y1 = v;
    samples[j] = v;
    power += v * v;
  }
  if (power < n * 1e-10) return false;
  const scale = Math.min(8, target * Math.sqrt(n / power));
  const width = Math.min(n / 4, 40);
  for (let j = 0; j < n; j++) {
    const t = smooth(Math.min(j, n - 1 - j) / width);
    const delta = scale * samples[j] - y[from + j];
    y[from + j] += strength * 0.76 * t * delta;
  }
  return true;
}
function ranges(phones) {
  const result = new Map();
  for (const p of phones) {
    if (p.start < p.group.start || !p.group.nucleus.includes(p.symbol))
      continue;
    const range = result.get(p.group);
    if (range) {
      // A second vowel in a diphthong belongs to the same level estimate.
      if (range.to === p.start) range.to = p.end;
    } else result.set(p.group, { from: p.start, to: p.end });
  }
  return result;
}
function relative(p) {
  if (p.burst) {
    if ("bdɡ".includes(p.symbol)) return 0.12;
    return p.damped ? 0.17 : 0.21;
  }
  if ("sʃ".includes(p.symbol)) return 0.5;
  if ("zʒ".includes(p.symbol)) return 0.34;
  if (p.symbol === "θ") return 0.2;
  if (p.symbol === "f") return 0.23;
  if (p.symbol === "v") return 0.15;
  return 0.055;
}
export function balanceRelease(y, { score, pcm }, strength = 1) {
  if (!strength) return y;
  const span = ranges(score.phones);
  const frame = (t) => clamp(Math.round(t * rate), 0, y.length);
  for (const p of score.phones) {
    const nucleus = span.get(p.group);
    if (!p.noise || !nucleus) continue;
    const from = frame(p.start),
      to = frame(p.end),
      n = to - from;
    if (n < 24) continue;
    const onset = p.start < nucleus.from;
    const lo = frame(
      onset ? nucleus.from : Math.max(nucleus.from, nucleus.to - 0.2),
    );
    const hi = frame(
      onset ? Math.min(nucleus.to, nucleus.from + 0.2) : nucleus.to,
    );
    if (hi <= lo) continue;
    let power = 0;
    for (let i = lo; i < hi; i++) power += y[i] * y[i];
    const start = frame(nucleus.from),
      end = frame(nucleus.to);
    let total = power;
    for (let i = start; i < lo; i++) total += y[i] * y[i];
    for (let i = hi; i < end; i++) total += y[i] * y[i];
    const level =
      0.55 * Math.sqrt(power / (hi - lo)) +
      0.45 * Math.sqrt(total / (end - start));
    const target = Math.min(0.2, level) * relative(p);
    if (target < 1e-5) continue;
    const samples = new Float32Array(n);
    if (p.burst && p.symbol === "p" && !p.damped) {
      const lipLevel = target * (onset ? 1.24 : 0.88);
      if (lipRelease(y, pcm, from, samples, p.noise[0], lipLevel, strength))
        continue;
    }
    const meter = highPass(),
      noise = highPass();
    const width = Math.min(n * 0.24, p.burst ? 60 : 180);
    let actual = 0,
      ref = 0;
    for (let i = Math.max(0, from - 32); i < to; i++) {
      const top = meter(y[i]),
        source = noise(pcm[i]);
      if (i < from) continue;
      const j = i - from,
        taper = smooth(Math.min(j, n - 1 - j) / width);
      samples[j] = source * taper;
      actual += top * top;
      ref += samples[j] * samples[j];
    }
    const present = Math.sqrt(actual / n);
    if (present < target) {
      const boost = Math.min(
        8,
        Math.sqrt(
          Math.max(0, target * target * n - actual) / Math.max(ref, 1e-12),
        ),
      );
      for (let j = 0; j < n; j++) y[from + j] += strength * boost * samples[j];
    } else {
      const depth = 0.6 * strength * (1 - Math.max(0.45, target / present));
      for (let j = 0; j < n; j++)
        y[from + j] *= 1 - depth * smooth(Math.min(j, n - 1 - j) / width);
    }
  }
  return y;
}
