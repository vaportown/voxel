// Move the middle pitch knot to the predicted energy centroid of the
// nucleus. Independently vary pitch excursions in semitones within a phrase.
import { power } from "./phase-blend.mjs";

export const accents = {
  x0: { center: true, expand: 1 },
  x1: { center: false, expand: 1.3 },
  x2: { center: false, expand: 1.5 },
  x3: { center: true, expand: 1.3 },
  x4: { center: true, expand: 1.5 },
};

// Compare a wider register with a soft limit and two ways of dividing
// the excursion between vowel centers and the knots shared by neighbors.
export const ranges = {
  rp0: { center: true, expand: 1.65 },
  rp1: { center: true, expand: 1.65, knee: 3 },
  rp2: { center: true, expand: 1.65, edge: 1.3 },
  rp3: { center: true, expand: 1.3, edge: 1.65 },
};

function centroid(note, inputs, rows) {
  // Speech onset and coda exclude both adjacent consonants. The two
  // parts of a diphthong share a single pitch gesture.
  const start = note.group.start, end = note.end - note.speech.coda;
  let total = 0, moment = 0;
  for (let i = Math.floor(start * 100); i < rows.length && i / 100 < end; i++) {
    if (i / 100 < start || !inputs[i]) continue;
    const energy = power(rows[i]);
    total += energy;
    moment += energy * (i / 100 - start);
  }
  const width = end - start;
  const offset = total ? moment / total : width / 2;
  return start + Math.max(width / 4, Math.min(3 * width / 4, offset));
}

function median(notes, first, end) {
  // Count each shared edge once. A pause starts a new pitch register.
  const knots = [notes[first].speech.pitch[0]];
  for (let i = first; i < end; i++) {
    const [, middle, last] = notes[i].speech.pitch;
    knots.push(middle, last);
  }
  knots.sort((a, b) => a - b);
  return knots[(knots.length - 1) / 2];
}

function interpolate(a, b, u) {
  const x = Math.max(0, Math.min(1, u));
  return a + (b - a) * x * x * (3 - 2 * x);
}

export function accent(source, inputs, rows, { center, expand, edge = expand, knee = Infinity }) {
  if (!source.spoken || source.position || inputs.length !== rows.length ||
      rows.length !== Math.ceil(source.frames / 240) || typeof center !== "boolean" ||
      ![expand, edge].every(x => Number.isFinite(x) && x > 0) ||
      !(knee === Infinity || (Number.isFinite(knee) && knee > 0)))
    throw Error("Expected a fresh speech score, matching frames, and accent settings");
  const { notes } = source.score;
  const tracks = [];
  for (let first = 0; first < notes.length;) {
    let end = first + 1;
    while (end < notes.length && !notes[end].group.attack) end++;
    const anchor = median(notes, first, end);
    for (let i = first; i < end; i++) {
      const note = notes[i];
      const middle = center ? centroid(note, inputs, rows) : (note.start + note.end) / 2;
      const pitch = note.speech.pitch.map((v, j) => {
        // A single edge multiplier on both sides keeps joins continuous.
        // The soft limit has unit slope at the knee and 2 semitones of headroom.
        const delta = (j === 1 ? expand : edge) * (v - anchor);
        const excess = Math.abs(delta) - knee;
        const excursion = excess > 0 ? Math.sign(delta) * (knee + 2 * Math.tanh(excess / 2)) : delta;
        return Math.max(36, Math.min(84, anchor + excursion));
      });
      tracks.push({ middle, pitch, scratch: { ...note.speech, pitch: [0, 0, 0] } });
    }
    first = end;
  }

  // Give the Singer one pitch at its control hop. Its ordinary oscillator
  // smoothing, jitter, and the projection's pitch clock then agree. Keep
  // the original note timings, speech gestures, and caller's score intact.
  const update = source.update;
  source.update = function (t) {
    let i = this.ni;
    while (i + 1 < notes.length && t >= notes[i].end) i++;
    const note = notes[i], original = note.speech;
    const { middle, pitch: [a, b, c], scratch } = tracks[i];
    const pitch = t < middle
      ? interpolate(a, b, (t - note.start) / (middle - note.start))
      : interpolate(b, c, (t - middle) / (note.end - middle));
    scratch.pitch.fill(pitch);
    note.speech = scratch;
    try {
      update.call(this, t);
    } finally {
      note.speech = original;
    }
  };
}
