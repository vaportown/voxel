// Training only. Map each planned boundary to the corresponding teacher time.
// Token spans include the teacher's duration offset and half of each space.
import { vowel } from "../plan.mjs";

const lerp = (a, b, u) => a + (b - a) * u;

// Search inside one token for a release. Favor a sudden increase in the
// upper bands over a later vowel peak. Keep the prior on weak evidence.
export function releaseTime(target, start, end, fraction) {
  const prior = lerp(start, end, fraction);
  let best = 5,
    found = prior;
  const first = Math.max(1, Math.ceil(100 * (start + 0.2 * (end - start))));
  const last = Math.min(target.length - 1, Math.floor(100 * (end - 0.006)));
  for (let i = first; i <= last; i++) {
    const time = i / 100;
    if (Math.abs(time - prior) > 0.032) continue;
    let change = 0;
    for (let b = 17; b < 37; b++)
      change += Math.max(-85, target[i][b]) - Math.max(-85, target[i - 1][b]);
    const score = change / 20 - 120 * Math.abs(time - prior);
    if (score > best) {
      best = score;
      found = time - 0.005;
    }
  }
  return Math.max(
    start + 0.12 * (end - start),
    Math.min(end - 0.004, lerp(prior, found, 0.8)),
  );
}

export function alignment(score, row, spans, edges, target) {
  const knots = [];
  let cursor = 0;
  const phones = score.phones;
  if (
    row.segments.length !== spans.length ||
    spans.length !== score.notes.length ||
    edges.length !== row.input.length + 1
  )
    throw Error("Missing phone alignment");
  function add(t, y) {
    const prev = knots.at(-1);
    if (
      !Number.isFinite(t) ||
      !Number.isFinite(y) ||
      (prev && (t <= prev[0] || y <= prev[1]))
    )
      throw Error("Nonmonotone phone alignment");
    knots.push([t, y]);
  }

  // A single affricate token covers two planned gestures. Preserve their
  // local split and mark only the closure-to-release boundary of the stop.
  function margin(begin, end, left, right) {
    for (let i = begin; i < end; i++) {
      const token = row.input[i];
      const symbols = token === "ʧ" ? "tʃ" : token === "ʤ" ? "dʒ" : token;
      const start = i === begin ? left : edges[i],
        finish = i + 1 === end ? right : edges[i + 1];
      for (const [j, symbol] of [...symbols].entries()) {
        const p = phones[cursor++];
        if (!p || p.symbol !== symbol || p.burst)
          throw Error("Mismatched teacher consonant");
        const from = lerp(start, finish, j / symbols.length);
        const to = lerp(start, finish, (j + 1) / symbols.length);
        add(p.start, from);
        if (phones[cursor]?.burst) {
          const q = phones[cursor++];
          if (q.symbol !== symbol) throw Error("Missing stop closure");
          add(
            q.start,
            releaseTime(
              target,
              from,
              to,
              (q.start - p.start) / (q.end - p.start),
            ),
          );
        }
      }
    }
  }

  for (const [j, note] of score.notes.entries()) {
    const [start, a, b, end] = spans[j];
    const [on, left, right, off] = row.segments[j].edges;
    margin(on, left, start, a);
    const v = phones[cursor];
    if (!v || v.group !== note.group || !(v.symbol in vowel))
      throw Error("Missing teacher vowel");
    add(v.start, a);
    while (
      phones[cursor]?.group === note.group &&
      phones[cursor].symbol in vowel
    )
      cursor++;
    margin(right, off, b, end);
  }
  if (cursor !== phones.length) throw Error("Incomplete alignment");
  add(phones.at(-1).end, spans.at(-1)[3]);
  return knots;
}

// Interpolate in decibels at the warped frame centre. This avoids copying
// the same release frame to both sides of a cluster boundary by rounding.
export function targets(knots, spectrum) {
  let k = 0;
  return (t) => {
    while (k + 2 < knots.length && knots[k + 1][0] <= t) k++;
    const [l, a] = knots[k],
      [r, b] = knots[k + 1];
    const pos = Math.max(
      0,
      Math.min(spectrum.length - 1, 100 * lerp(a, b, (t - l) / (r - l))),
    );
    const lo = Math.floor(pos),
      hi = Math.ceil(pos);
    return spectrum[lo].map((x, i) => lerp(x, spectrum[hi][i], pos - lo));
  };
}
