// Speech uses the same carrier as singing. The optional postfilter consumes
// the planned phones and keeps at most one 30 ms analysis window ahead.
import { Singer } from "./singer.mjs";
import { frames, predictor } from "./contour.mjs";
import model from "./contour-profile.mjs";
import { SpectralStream } from "./trajectory.mjs";

let predict;
function* envelopes(source, line) {
  predict ??= predictor(model);
  for (const x of frames(
    line,
    Math.ceil(source.frames / 240),
    source.score.lead,
    source.score,
  ))
    yield predict(x);
}
export function createVoice(line, voice = {}, contour) {
  const source = new Singer(line, voice);
  if (!(contour ?? source.spoken)) return source;
  if (!source.spoken)
    throw Error("The learned spectrum requires a speech line.");
  const stream = new SpectralStream(source, envelopes(source, line));
  stream.set = (changes) => source.set(changes);
  return stream;
}

export function renderVoice(line, voice = {}, contour) {
  const source = createVoice(line, voice, contour);
  const out = new Float32Array(source.frames);
  source.read(out);
  return out;
}
