// Estimate which part of the carrier the physical tract can predict
// from its own history. Feed the remainder into the learned filter.
const hop = 240, radius = 360;
const window = Float64Array.from({ length: 2 * radius }, (_, i) =>
  .5 - .5 * Math.cos(Math.PI * i / radius));

export const residuals = {
  lp0: { order: 10, amount: .65 },
  lp1: { order: 10, amount: 1 },
  lp2: { order: 24, amount: 1 },
};

// Autocorrelation LPC with a small diagonal load. The zero lag coefficient
// is one, so a new impulse survives before any later sample can influence it.
function predictor(pcm, center, order) {
  const x = new Float64Array(window.length);
  for (let i = 0; i < x.length; i++) x[i] = (pcm[i + center - radius] ?? 0) * window[i];
  const r = new Float64Array(order + 1);
  for (let j = 0; j <= order; j++) {
    let value = 0;
    for (let i = j; i < x.length; i++) value += x[i] * x[i - j];
    r[j] = value;
  }
  const coeff = new Float64Array(order + 1);
  coeff[0] = 1;
  let energy = r[0] * 1.001 + 1e-10;
  for (let k = 1; k <= order; k++) {
    let err = r[k];
    for (let j = 1; j < k; j++) err += r[k - j] * coeff[j];
    const reflection = Math.max(-.98, Math.min(.98, -err / energy));
    for (let lo = 1, hi = k - 1; lo <= hi; lo++, hi--) {
      const a = coeff[lo], b = coeff[hi];
      coeff[lo] = a + reflection * b;
      coeff[hi] = b + reflection * a;
    }
    coeff[k] = reflection;
    energy *= 1 - reflection * reflection;
  }
  return coeff;
}

export function residualCarrier({ carrier, phones }, { order, amount }) {
  if (!Number.isInteger(order) || order < 1 || order > 24 || !(amount >= 0 && amount <= 1))
    throw Error("Expected a prediction order from 1 to 24 and a fraction from 0 to 1");
  const out = carrier.slice();
  // Never read history across a break or a voiceless closure.
  const blocks = [];
  let last;
  for (const p of phones) {
    if (p.voice && !p.burst) {
      if (last?.linked && last.voice && !last.burst && Math.abs(last.end - p.start) < 1e-7)
        blocks.at(-1).end = p.end;
      else blocks.push({ start: p.start, end: p.end });
    }
    last = p;
  }
  for (const block of blocks) {
    const start = Math.ceil(block.start * 24000);
    const x = carrier.subarray(start, Math.ceil(block.end * 24000));
    if (x.length <= order) continue;
    let before = predictor(x, 0, order);
    for (let n = 0; n < x.length; n += hop) {
      const after = predictor(x, n + hop, order);
      for (let i = n; i < Math.min(x.length, n + hop); i++) {
        const f = (i - n) / hop;
        let delta = 0;
        for (let j = 1; j <= Math.min(order, i); j++)
          delta += x[i - j] * (before[j] + f * (after[j] - before[j]));
        const fade = Math.min(1, i / 120, (x.length - 1 - i) / 120);
        out[start + i] += delta * amount * fade;
      }
      before = after;
    }
  }
  return out;
}
