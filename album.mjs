import { plan } from "./plan.mjs";
import { fromAlbum as partLine } from "./score.mjs";

const names = ["soprano", "alto", "tenor", "bass"];

// In a round each slot points directly to the written phrase. Shift the
// whole phrase, including its pickup, without following another entry.
function sections(phrases, part) {
  const selected = [];
  let count = 0;
  for (const [i, phrase] of phrases.entries()) {
    const { entries, start } = phrase;
    const index = entries === undefined ? i : entries[part];
    if (index === null) continue;
    if (!Number.isInteger(index) || index < 0 || index >= phrases.length)
      throw Error("Use a phrase index or null for each round entry.");
    const source = phrases[index];
    count += source.notes.length;
    if (count > 10000) throw Error("Use at most 10000 notes per part.");
    if (index === i) {
      selected.push(source);
      continue;
    }
    if (![start, source.start].every((t) => Number.isFinite(t) && t >= 0))
      throw Error("Give both phrases a start time in seconds.");
    const notes = source.notes.map((note) => {
      if (
        !Array.isArray(note) ||
        !Number.isFinite(note[0]) ||
        note[0] < source.start
      )
        throw Error("Start each note at or after its phrase starts.");
      const shifted = note.slice(0, 8);
      shifted[0] = start + (note[0] - source.start);
      return shifted;
    });
    selected.push({ notes });
  }
  if (!selected.length) throw Error("Include a sung phrase for each part.");
  return selected;
}

// Album times already include the lead-in. A numeric argument retains
// the single-part score API used by the command line.
export function fromAlbum(album, options = {}) {
  if (typeof options === "number") return partLine(album, options);
  if (!options || typeof options !== "object" || Array.isArray(options))
    throw Error("Pass album options or a part number.");
  if (!Array.isArray(album?.phrases) || !album.phrases.length)
    throw Error("Expected an album score with phrases.");
  for (const phrase of album.phrases) {
    if (!Array.isArray(phrase?.notes) || !phrase.notes.length)
      throw Error("Expected a phrase with notes.");
    const { entries } = phrase;
    if (
      entries !== undefined &&
      (!Array.isArray(entries) || entries.length !== 4)
    )
      throw Error("Give each round four entries in soprano to bass order.");
  }
  const { lead = 0 } = options;
  const scores = names.map((_, part) => sections(album.phrases, part));
  let { duration } = album;
  if (duration === undefined) {
    // The last active phrase can differ across parts of a round.
    duration = Math.max(
      ...scores.map((phrases) => {
        const last = phrases.at(-1).notes.at(-1);
        return last?.[0] + last?.[1];
      }),
    );
  }
  return names.map((name, part) => {
    const line = partLine({ phrases: scores[part], duration }, part);
    plan(line, lead);
    return { part, name, line, lead };
  });
}
