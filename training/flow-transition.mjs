// Rebuild the excitation at a consonant join before the spectral projection.
// The clock, phone boundaries, and predicted bands stay fixed.
import { vowel } from "../plan.mjs";
import { rate } from "../singer.mjs";

export const transitions = {
  tr0: { voicing: .55, aspiration: 0 },
  tr1: { voicing: 0, aspiration: .55 },
  tr2: { voicing: .55, aspiration: .55 },
  tr3: { voicing: .9, aspiration: .9 },
};

const ramp = x => {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2 * u);
};

function linked(a, b) {
  return a.linked && b && Math.abs(a.end - b.start) < 1e-7;
}

// Work in short, nonoverlapping regions. Solve for the gain of the wet
// signal after the taper so the edit preserves each region's input power.
function replace(out, carrier, start, end, strength, source) {
  const first = Math.max(0, Math.ceil(start * rate));
  const last = Math.min(out.length, Math.ceil(end * rate));
  if (last - first <= 2) return;
  const energy = new Float64Array(last - first + 1);
  for (let i = first; i < last; i++)
    energy[i - first + 1] = energy[i - first] + carrier[i] ** 2;
  if (!energy.at(-1)) return;
  const fade = Math.min(.004 * rate, (last - first - 1) / 3);
  const weight = i => strength * ramp(Math.min(i - first, last - 1 - i) / fade);
  let a = 0, b = 0, c = 0, peak = 0;
  for (let i = first; i < last; i++) {
    const w = weight(i);
    if (!w) continue;
    // Follow local amplitude over 8 ms without borrowing energy across a rest.
    const lo = Math.max(first, i - 96), hi = Math.min(last, i + 96);
    const rms = Math.sqrt((energy[hi - first] - energy[lo - first]) / (hi - lo));
    const sample = out[i] = rms * source(i, (i - first) / (last - first));
    const dry = (1 - w) * carrier[i], wet = w * sample;
    a += wet * wet;
    b += wet * dry;
    c += carrier[i] ** 2 - dry * dry;
    peak = Math.max(peak, Math.abs(sample));
  }
  const gain = a ? Math.min(1 / peak, (Math.sqrt(b * b + a * c) - b) / a) : 0;
  for (let i = first; i < last; i++)
    out[i] = gain ? carrier[i] + weight(i) * (gain * out[i] - carrier[i]) : carrier[i];
}

export function transitionCarrier({ carrier, physical, noise, cycles, phones }, { voicing, aspiration }) {
  if (![physical, noise, cycles].every(x => x.length === carrier.length))
    throw Error("Expected matching excitation streams");
  if (![voicing, aspiration].every(x => Number.isFinite(x) && x >= 0 && x <= 1))
    throw Error("Expected transition strengths between 0 and 1");
  const out = new Float32Array(carrier);
  for (const [j, p] of phones.entries()) {
    const next = phones[j + 1];
    if (voicing && "bdɡvzʒð".includes(p.symbol)) {
      const stop = "bdɡ".includes(p.symbol);
      const opens = linked(p, next) && next.voice >= .5;
      // Carry the oscillator through voiced constrictions. Pressure reduces
      // periodic drive during closure. On release the buzz returns before
      // the vowel. Frication varies with glottal opening within each cycle.
      replace(out, carrier, p.start, p.end, voicing, (i, u) => {
        const phase = 2 * Math.PI * cycles[i];
        const pulse = Math.sin(phase) - .3 * Math.sin(2 * phase);
        const jet = 12 * (noise[i] - .7 * noise[i - 1]) + 5 * (physical[i] - physical[i - 1]);
        if (p.burst) return jet + (opens ? 1.5 * ramp(u) : 0) * pulse;
        if (stop) return (1 - .7 * ramp(u)) * pulse + .06 * jet;
        const open = .65 - .35 * Math.cos(phase);
        const drive = opens ? .75 + .6 * ramp(u) : .75 - .5 * ramp(u);
        return drive * pulse + open * jet;
      });
    }
    if (aspiration && p.burst && p.aspirated && !p.damped && linked(p, next)
        && (next.symbol in vowel || "ɹlwj".includes(next.symbol))) {
      // Leave the initial release intact. Carry turbulent flow across the
      // boundary for a place-dependent interval, capped on short syllables.
      const tail = p.symbol === "p" ? .012 : p.symbol === "t" ? .016 : .020;
      const end = p.end + Math.min(tail, .4 * (next.end - next.start));
      replace(out, carrier, (p.start + p.end) / 2, end, aspiration, i =>
        noise[i] - .45 * noise[i - 1]);
    }
  }
  return out;
}
