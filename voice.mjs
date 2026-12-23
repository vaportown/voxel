// The postfilter consumes the same timed phones as the singer. It reads
// ahead by at most the 30 ms analysis window and preserves score length.
import { Singer, rate } from "./singer.mjs";
import { vowel } from "./plan.mjs";
import { frames, predictor, gestureMix } from "./contour.mjs";
import model from "./contour-profile.mjs";
import contactsModel from "./contacts-profile.mjs";
import songModel from "./song-profile.mjs";
import { enhancer } from "./clarity.mjs";
import { SpectralStream } from "./trajectory.mjs";

const filters = {
  formants: [0.7, 0],
  attacks: [0, 0.8],
  combined: [0.55, 0.6],
};
const predictors = new WeakMap();
function* envelopes(source, line, profile, adjust) {
  if (!predictors.has(profile)) predictors.set(profile, predictor(profile));
  const predict = predictors.get(profile);
  for (const x of frames(
    line,
    Math.ceil(source.frames / 240),
    source.score.lead,
    source.score,
    profile.version,
  )) {
    const bands = predict(x);
    yield adjust ? adjust(bands) : bands;
  }
}

// Learn consonants and the edges of vowels from speech. Fade back to
// the unmodified singer in the middle of a sustain. A pitch change on
// a tied note does not re-trigger the start of the syllable.
function sungMix({ phones }) {
  let i = 0;
  return (sample) => {
    const t = sample / rate;
    while (i < phones.length && phones[i].end <= t) i++;
    const p = phones[i];
    if (!p || t < p.start) return 1;
    if (!(p.symbol in vowel)) return 1;
    const next = phones[i + 1];
    const end =
      next?.group === p.group && next.symbol in vowel ? next.end : p.end;
    const distance = Math.min(t - p.group.start, end - t);
    const u = Math.max(0, Math.min(1, (distance - 0.09) / 0.18));
    return 1 - u * u * (3 - 2 * u);
  };
}

function filtered(source, line, profile, adjust) {
  const edges =
    source.spoken || profile.version === 3 ? undefined : sungMix(source.score);
  const gestures = gestureMix(source.score.phones);
  const stream = new SpectralStream(
    source,
    envelopes(source, line, profile, adjust),
    edges && gestures ? (i) => edges(i) * gestures(i) : (edges ?? gestures),
  );
  stream.set = (changes) => source.set(changes);
  return stream;
}

export function createVoice(line, voice = {}, contour) {
  const source = new Singer(line, voice);
  if (contour === "contacts") {
    if (!source.spoken) throw Error("Contacts requires a speech score");
    return filtered(source, line, contactsModel);
  }
  if (contour === "sung") {
    if (source.spoken) throw Error("The singing model requires a song");
    return filtered(source, line, songModel);
  }
  if (typeof contour === "string" && Object.hasOwn(filters, contour)) {
    if (!source.spoken) throw Error("Speech clarity requires a spoken line");
    return filtered(source, line, model, enhancer(...filters[contour]));
  }
  if (contour !== undefined && typeof contour !== "boolean")
    throw Error(
      "Choose true, false, sung, contacts, formants, attacks, or combined for the filter",
    );
  return (contour ?? source.spoken) ? filtered(source, line, model) : source;
}

function collect(source) {
  const out = new Float32Array(source.frames);
  source.read(out);
  return out;
}

export function renderVoice(line, voice = {}, contour) {
  return collect(createVoice(line, voice, contour));
}

// The training comparison uses the streaming implementation with frozen
// candidate weights before installing a profile.
export function renderWithProfile(line, voice, profile) {
  return collect(filtered(new Singer(line, voice), line, profile));
}
