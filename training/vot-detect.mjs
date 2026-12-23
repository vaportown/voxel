// Acoustic estimate of positive VOT. The score bounds the search on each
// recording's own clock. Neither landmark is copied from a token boundary.
import { rate } from "../tract.mjs";

const hop = rate / 1000, lowHop = hop / 3;
const ms = t => Math.round(t * 1000);

// Use broadband first differences to emphasize the transient. Compare
// 2 ms after each candidate against the preceding 6 ms of closure.
function release(pcm, start, end, power) {
  const energy = new Float64Array(end - start + 1);
  const raw = new Float64Array(energy.length);
  for (let j = start; j < end; j++) {
    let p = 0, signal = 0;
    for (let i = j*hop; i < (j+1)*hop; i++) {
      p += (pcm[i] - (pcm[i-1] ?? 0))**2;
      signal += pcm[i]**2;
    }
    raw[j-start+1] = raw[j-start] + signal / hop;
    energy[j-start+1] = energy[j-start] + p / hop;
  }
  const floor = power * 1e-5;
  let best = 4, at = null;
  for (let j = 6; j <= end - start - 2; j++) {
    const before = (energy[j] - energy[j-6])/6;
    const after = (energy[j+2] - energy[j])/2;
    // Reject a falling edge of the previous voiced sound.
    if (after < power * .0003 || (raw[j+2]-raw[j])/2 <= (raw[j]-raw[j-6])/6) continue;
    const rise = after / (before + floor);
    if (rise > best) {
      best = rise;
      at = j + start;
    }
  }
  return at;
}

// Symmetric low pass before decimating to 8 kHz. Keep timing centered.
function lowpass(pcm, start, end) {
  const y = new Float64Array((end-start)*lowHop);
  for (let j = 0; j < y.length; j++) {
    const i = start*hop + 3*j;
    let x = 5*pcm[i];
    for (let k = 1; k <= 4; k++) x += (5-k)*((pcm[i-k] ?? 0) + (pcm[i+k] ?? 0));
    y[j] = x/25;
  }
  return y;
}

// The combined energy normalization penalizes a one-sided transient.
// Measure from the left edge so future cycles cannot fill a silent lead.
function correlation(y, start, count, lag) {
  let xy = 0, power = 0;
  for (let i = start; i < start + count; i++) {
    const a = y[i], b = y[i+lag];
    xy += a*b;
    power += a*a + b*b;
  }
  return 2*xy / Math.max(power, 1e-14);
}

function period(y, start, end) {
  let best = .47, length = 0;
  for (let lag = 20; lag <= Math.min(88, (end-start)/2); lag++) {
    const score = correlation(y, start, end-start-lag, lag) - .0008*lag;
    if (score > best) {
      best = score;
      length = lag;
    }
  }
  return length;
}

export function detect(pcm, event) {
  const { start, release: prior, finish, vowelStart, vowelEnd } = event;
  if (![start, prior, finish, vowelStart, vowelEnd].every(Number.isFinite) ||
      !(start >= 0 && start < prior && prior < finish && vowelEnd > vowelStart)) return null;
  const left = Math.max(0, ms(start)-3), right = Math.min(ms(vowelEnd), Math.floor(pcm.length/hop));
  const onset = ms(vowelStart), span = right - onset;
  if (span < 25 || onset - left < 6) return null;
  const middle = onset + Math.round(span/2);
  const a = Math.max(onset, middle-16), b = Math.min(right, middle+16);
  let power = 0;
  for (let i = a*hop; i < b*hop; i++) power += pcm[i]**2;
  power /= (b-a)*hop;
  if (!(power > 1e-8)) return null;
  const burst = release(pcm, left, onset+6, power);
  if (burst === null) return null;
  const y = lowpass(pcm, burst, right);
  const p = period(y, Math.max(0, a-burst)*lowHop, (b-burst)*lowHop);
  if (!p) return null;

  const lo = Math.round(.82*p), hi = Math.round(1.2*p);
  let sustained = 0;
  for (let j = 0; j+p+hi <= y.length && j <= 130*lowHop; j += lowHop) {
    let energy = 0;
    for (let i = j; i < j+p; i++) energy += y[i]**2;
    let score = 0;
    if (energy > power*p*.015)
      for (let lag = lo; lag <= hi; lag++)
        score = Math.max(score, correlation(y, j, p, lag));
    sustained = score > .62 ? sustained+1 : 0;
    if (sustained >= 4) {
      // A partial first cycle can meet the threshold. Place the estimate
      // near the midpoint of the first accepted cycle.
      if (j === 3*lowHop) return null;
      const lag = Math.round((j + .55*p) / lowHop) - 3;
      if (lag < 3) return null;
      return { burst, voice: burst + lag, lag };
    }
  }
  return null;
}
