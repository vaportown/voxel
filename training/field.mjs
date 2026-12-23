// A speech-only correction to the mixed signal. Use separate trajectories
// for a stop's closure and burst. Vowels include both diphthong segments.
import { vowel, consonant } from "../plan.mjs";
import { rate } from "../tract.mjs";
import { decompose } from "./stop-wave.mjs";

export const field = {
  fd1: { fit: "joint", amount: 1 },
  fd0: { fit: "text", amount: 1 },
  fd2: { fit: "sound", amount: 1 },
};
export const inventory = [...Object.keys(vowel), ...consonant, ..."pbtdkɡ".split("").map(p => p + "+")];
export const width = 7;
export const caps = inventory.map(p => p in vowel ? 3 : 5);
export const stages = [.14, .50, .86];

export function validateField(model) {
  if (model?.version !== 1 || JSON.stringify(model.inventory) !== JSON.stringify(inventory))
    throw Error("Unexpected phone inventory");
  for (const { fit } of Object.values(field)) {
    const rows = model[fit];
    if (!Array.isArray(rows) || rows.length !== inventory.length * stages.length ||
        !rows.every((r,i) => Array.isArray(r) && r.length === width &&
          r.every(v => Number.isFinite(v) && Math.abs(v) <= caps[Math.floor(i/stages.length)])))
      throw Error("Invalid speech gains");
  }
  return model;
}

// Zero correction on rests and singing. Do not stretch or resample the
// source. Use sample positions at full precision, including short bursts.
export function nodes(score) {
  const points = [];
  const phones = score.phones;
  const connected = (a,b) => a?.group?.speech && b?.group?.speech && Math.abs(a.end-b.start) < 1e-8;
  for (const [i,p] of phones.entries()) {
    if (!p.group?.speech) continue;
    const index = inventory.indexOf(p.symbol + (p.burst ? "+" : ""));
    if (index < 0 || !(p.end > p.start)) throw Error("Invalid speech phone");
    if (!connected(phones[i-1],p)) points.push([p.start*rate,0]);
    for (const [k,phase] of stages.entries())
      points.push([(p.start + phase*(p.end-p.start))*rate,1+index*stages.length+k]);
    if (!connected(p,phones[i+1])) points.push([p.end*rate,0]);
  }
  return points;
}

export function channels(pcm) {
  const bands = decompose(pcm,0,pcm.length);
  const data = new Float32Array(width*pcm.length);
  for (let i=0; i<pcm.length; i++)
    for (let j=0; j<width; j++) data[i*width+j] = bands[j][i];
  return data;
}

export function mix(pcm, bands, points, gains, amount) {
  if (!points.length || !amount) return pcm;
  const gain = [Array(width).fill(0), ...gains.map(r => r.map(v => Math.expm1(v*amount*Math.LN10/20)))];
  const out = pcm.slice();
  for (let k=1; k<points.length; k++) {
    const [a,left] = points[k-1], [b,right] = points[k];
    if (!(b>a)) throw Error("Nonmonotone gain trajectory");
    if (!(left || right)) continue;
    for (let i=Math.max(0, Math.ceil(a)); i<b && i<pcm.length; i++) {
      const w = (i-a)/(b-a);
      let delta = 0;
      for (let j=0; j<width; j++)
        delta += bands[i*width+j] * ((1-w)*gain[left][j]+w*gain[right][j]);
      out[i] = Math.max(-1,Math.min(1,pcm[i]+delta));
    }
  }
  return out;
}

export function applyField(pcm,score,model,setting) {
  const points = nodes(score);
  return points.length ? mix(pcm,channels(pcm),points,model[setting.fit],setting.amount) : pcm;
}
