// The speech score contains one note per syllable. Only a token that
// begins a new word should restart the alternate predictor's context.
import { dimensions } from "../contour.mjs";
import { tokenize } from "../english.mjs";
import { power } from "./phase-blend.mjs";
import { match } from "./shape-contrast.mjs";

export const nuclei = {
  nj0: { continuous: true, lexical: true },
  njv: { continuous: true, lexical: false },
  njw: { continuous: false, lexical: true },
};

export function markWords(line, text, dictionary) {
  const tokens = tokenize(text, dictionary).filter(t => !t.pause);
  let i = 0;
  const marked = line.map(note => {
    if (note[0] === null) return note;
    const token = tokens[i++];
    if (!note[3] || token?.ipa !== note[2]) throw Error("Word and score disagree");
    return [...note.slice(0, 3), { ...note[3], wordStart: !token.continuation }];
  });
  if (i !== tokens.length) throw Error("Missing syllables");
  return marked;
}

// Compute the distance to the outside of one moving vowel. End the
// gesture at the coda, even when the next syllable starts with a vowel.
export function vowelEdge(p, t, continuous) {
  const g = p.group;
  return continuous && g.speech && g.nucleus.length === 2
    ? Math.min(t - g.start, g.finish - g.speech.coda - t)
    : Math.min(t - p.start, p.end - t);
}

// Keep the original local phone and contact features. A null separator
// stops the 20, 60 and 120 ms spectral lags and the contrast smoother.
// Only this auxiliary prediction sees phrase flags at lexical joins.
export function wordEdges(score, inputs, rows, predict) {
  const { notes } = score;
  if (inputs.length !== rows.length || notes.some(n => typeof n.speech?.wordStart !== "boolean"))
    throw Error("Expected timed speech with word starts");
  const joins = notes.map(n => n.speech.wordStart && !n.group.attack);
  if (!joins.some(Boolean)) return rows;
  const isolated = [], index = [], weight = [];
  const fade = d => d < .06 ? .5 + .5 * Math.cos(Math.PI * d / .06) : 0;
  let j = 0;
  for (const [i, x] of inputs.entries()) {
    if (!x) {
      isolated.push(null);
      continue;
    }
    const t = i * .01;
    while (j + 1 < notes.length && notes[j].end <= t) {
      if (joins[++j]) isolated.push(null);
    }
    const { start, end } = notes[j];
    const left = joins[j], right = joins[j+1];
    index[i] = isolated.length;
    const alt = x.slice();
    if (left) alt[dimensions-2] = 1;
    if (right) alt[dimensions-1] = 1;
    isolated.push(alt);
    weight[i] = Math.max(left ? fade(t-start) : 0, right ? fade(end-t) : 0);
  }
  const other = predict(isolated);
  if (other.length !== isolated.length) throw Error("Incomplete word predictions");
  return rows.map((row,i) => {
    if (!weight[i]) return row;
    const alt = other[index[i]];
    for (const r of [row, alt])
      if (r?.length !== 40 || !r.every(db => db >= -110 && db <= 0))
        throw Error("Expected 40 active bands from -110 to 0 dB");
    const offset = 10 * Math.log10(power(row) / power(alt));
    const cap = 3 * weight[i];
    const trial = Float64Array.from(row, (db,k) =>
      db + weight[i] * Math.max(-3, Math.min(3, .4 * (alt[k]+offset-db))));
    return match(row, trial, cap);
  });
}
