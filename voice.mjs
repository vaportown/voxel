// The postfilter consumes the same timed phones as the singer. It reads
// ahead by at most the 30 ms analysis window and preserves score length.
import { Singer, rate } from "./singer.mjs";
import { vowel } from "./plan.mjs";
import { color, excitation } from "./quality.mjs";
import {
  frames,
  predictor,
  gestureMix,
  contextDimensions,
} from "./contour.mjs";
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
function network(profile) {
  if (!predictors.has(profile)) predictors.set(profile, predictor(profile));
  return predictors.get(profile);
}

function* envelopes(source, line, profile, adjust, blend) {
  const predict = network(profile);
  const classic = blend && network(model);
  const shape = color(source);
  let center = 0;
  for (const x of frames(
    line,
    Math.ceil(source.frames / 240),
    source.score.lead,
    source.score,
    profile.version,
  )) {
    const bands = predict(x);
    const target = adjust ? adjust(bands) : bands;
    const other = classic && x && classic(x.subarray(0, contextDimensions));
    yield x ? shape(target, center, other) : target;
    center += 240;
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

function filtered(source, line, profile, adjust, method) {
  const pulse = method === "pulse" || method === "hybrid";
  source.excite = excitation(pulse ? 0.9 : 0);
  const edges =
    source.spoken || profile.version === 3 ? undefined : sungMix(source.score);
  const gestures = gestureMix(source.score.phones);
  const stream = new SpectralStream(
    source,
    envelopes(source, line, profile, adjust, method === "blend"),
    edges && gestures ? (i) => edges(i) * gestures(i) : (edges ?? gestures),
    method === "projection" || method === "hybrid" || method === "blend",
  );
  stream.set = (changes) => source.set(changes);
  return stream;
}

// The evaluation driver and the installed voice share the exact stream.
export const candidates = Object.freeze(["pulse", "projection", "hybrid", "blend"]);
export const selected = "projection";
export function sourceVoice(line, voice, method) {
  if (!candidates.includes(method)) throw Error("Unknown speech renderer");
  const source = new Singer(line, voice);
  if (!source.spoken) throw Error("Source requires a speech score");
  return filtered(source, line, contactsModel, undefined, method);
}

export function createVoice(line, voice = {}, contour) {
  if (contour === "source") return sourceVoice(line, voice, selected);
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
      "Choose true, false, sung, contacts, source, formants, attacks, or combined for the filter",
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
export function renderWithProfile(line, voice, profile, method) {
  if (method !== undefined && method !== "projection")
    throw Error("Use projection or omit the rendering method.");
  return collect(
    filtered(new Singer(line, voice), line, profile, undefined, method),
  );
}
