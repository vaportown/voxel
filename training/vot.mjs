// Move the release and the return of periodic energy independently.
// No changes to pitch, the score, the sample count, or the vowel interior.
import { detect } from "./vot-detect.mjs";
import { rate } from "../tract.mjs";
import { stops } from "./stop-wave.mjs";

export const vot = {
  vt0: { release: true, voice: false },
  vt1: { release: true, voice: true },
  vt2: { release: false, voice: true },
};
// Contrast both directions at the same distance from the original /p/.
// Negative advances delay the burst. All other sounds keep their own clock.
export const later = { lt1: -6, lt2: -12, lt0: 6 };
export const symbols = ["p", "t", "k"];

export function events(score) {
  const aspirated = new Set(score.phones.filter(p => p.burst && p.aspirated).map(p => p.start));
  return stops(score).filter(e => e.side === "onset" && symbols.includes(e.stop) && aspirated.has(e.release));
}

export const advances = [0, -12, -6, 6, 12];
export const delays = [0, -16, -8, 8, 16];
export function validate(model) {
  if (model?.version !== 1 || symbols.some(s =>
    !advances.includes(model[s]?.advance) || !delays.includes(model[s]?.delay)))
    throw Error("Expected a timing grid point for each stop");
  return model;
}

const ms = rate / 1000;
function ease(x) {
  const u = Math.max(0, Math.min(1, x));
  return u*u*(3-2*u);
}

// Move the periodic onset by overlapping intact segments of the same
// utterance. Choose the join near the requested offset with the smallest
// normalized waveform mismatch. Never resample the glottal cycles.
function join(pcm, first, end, target) {
  let shift = 0, best = Infinity;
  for (let d = target-3*ms; d <= target+3*ms; d++) {
    let cost = 0, power = 0;
    for (let i = first; i < end; i += 3) {
      const a = pcm[i], b = pcm[i-d];
      cost += (a-b)**2;
      power += a*a+b*b;
    }
    const score = cost/(power+1e-8) + .08*((d-target)/(3*ms))**2;
    if (score < best) {
      shift = d;
      best = score;
    }
  }
  return shift;
}

export function prepare(pcm, e) {
  const first = Math.ceil(e.start*rate), vowel = Math.ceil(e.vowelStart*rate);
  const end = Math.floor(e.vowelEnd*rate);
  if (!(first >= 0 && first < vowel && vowel < end && end <= pcm.length))
    throw Error("Invalid onset intervals");
  const mark = detect(pcm, e);
  const limit = vowel+Math.floor(.45*(end-vowel));
  const region = { first, limit, voice: {}, burst: {} };
  if (!mark) return region;
  const burst = mark.burst*ms, voice = mark.voice*ms;
  // Never move a transient into its neighbor or across the original vowel.
  // The silent side and the aperiodic tail each need a short crossfade.
  const before = burst-first-5*ms;
  const after = Math.min(vowel, voice-4*ms)-burst-6*ms;
  const room = Math.min(before, after);
  if (room >= 3*ms) {
    for (const advance of advances) {
      if (!advance) continue;
      const d = -Math.sign(advance)*Math.min(Math.abs(advance)*ms,room);
      const a = Math.min(burst,burst+d)-5*ms;
      const b = Math.max(burst,burst+d)+6*ms;
      region.burst[advance] = { a, b, d, left: 4*ms, right: 5*ms };
    }
  }
  for (const delay of delays) {
    if (!delay) continue;
    const target = delay*ms;
    const b = voice+Math.max(target,0)+15*ms;
    const a = voice+Math.min(target,0)-8*ms;
    if (a < Math.max(vowel,burst+8*ms) || b > limit ||
        a-target-3*ms < burst+6*ms || b-target+3*ms >= end) continue;
    const d = join(pcm, b-9*ms, b, target);
    region.voice[delay] = { a, b, d, left: 5*ms, right: 9*ms };
  }
  return region;
}

function move(pcm, out, segment) {
  if (!segment) return;
  const { a, b, d, left, right } = segment;
  for (let i = a; i < b; i++) {
    const w = ease((i-a)/left)*ease((b-1-i)/right);
    out[i] = pcm[i] + w*(pcm[i-d]-pcm[i]);
  }
}

export function patch(pcm, out, region, point, mode) {
  if (mode.release) move(pcm, out, region.burst[point.advance]);
  if (mode.voice) move(pcm, out, region.voice[point.delay]);
}

export function applyVot(pcm, onsets, model, mode) {
  if (!onsets.length) return pcm;
  const out = pcm.slice();
  for (const e of onsets) patch(pcm, out, prepare(pcm, e), model[e.stop], mode);
  return out;
}
