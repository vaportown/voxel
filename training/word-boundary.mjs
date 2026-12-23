// Redistribute power across a stop boundary on the 10 ms prediction clock.
// Fractions refer to available power in the donor frame, before headroom limits.
export const boundary = {
  wb0: { release: .4, onset: 0 },
  wb1: { release: 0, onset: .4 },
  wb2: { release: .4, onset: .4 },
  wb3: { release: .7, onset: .7 },
};

const hz = Float64Array.from({ length: 40 }, (_, k) =>
  700 * Math.expm1(k * Math.log1p(10000 / 700) / 39));
const ramp = x => Math.max(0, Math.min(1, x));
const treble = hz.map(f => ramp((f - 900) / 900));
const bass = hz.map(f => ramp((850 - f) / 450));

// Each pair keeps its linear power in every band. Limit the receiving
// band to twice its original power so a quiet bin stays quiet.
function transfer(from, to, bands, fraction) {
  for (let k = 0; k < 40; k++) {
    if (!bands[k]) continue;
    const a = 10 ** (from[k] / 10), b = 10 ** (to[k] / 10);
    const moved = Math.min(fraction * bands[k] * (a - 1e-11), b, 1 - b);
    if (moved <= 0) continue;
    from[k] = 10 * Math.log10(a - moved);
    to[k] = 10 * Math.log10(b + moved);
  }
}

function linked(a, b) {
  return a.linked !== false && Math.abs(a.end - b.start) < 1e-7;
}

export function applyBoundary(phones, inputs, rows, { release, onset }) {
  if (inputs.length !== rows.length) throw Error("Expected matching acoustic frames");
  if (![release, onset].every(v => Number.isFinite(v) && v >= 0 && v <= 1))
    throw Error("Expected power fractions between 0 and 1");
  let p = 0;
  const owner = inputs.map((input, i) => {
    if (!input) return;
    const t = i * .01;
    while (p < phones.length && phones[p].end <= t) p++;
    if (phones[p]?.start <= t) return phones[p];
  });
  const out = rows.slice();
  function edit(i) {
    if (out[i] === rows[i]) {
      const row = rows[i];
      if (row?.length !== 40 || !row.every(v => v >= -110 && v <= 0))
        throw Error("Expected 40 active bands from -110 to 0 dB");
      out[i] = row.slice();
    }
    return out[i];
  }
  for (let i = 1; i < owner.length; i++) {
    const a = owner[i - 1], b = owner[i];
    if (!a || !b || a === b || !linked(a, b)) continue;
    // Leave damped releases in clusters alone. Mirror up to two frames
    // across the release, with a weaker change away from the boundary.
    if (release && b.burst && !b.damped && !a.burst && a.symbol === b.symbol) {
      transfer(edit(i - 1), edit(i), treble, release);
      if (owner[i - 2] === a && owner[i + 1] === b)
        transfer(edit(i - 2), edit(i + 1), treble, release * .5);
    }
    if (!onset || !a.burst || a.damped || !(b.voice >= .5)) continue;
    // Keep bass out of a voiceless release. After a voiced stop bring
    // voicing forward within the following phone, preserving the burst.
    if ("ptk".includes(a.symbol))
      transfer(edit(i - 1), edit(i), bass, onset);
    else if ("bdɡ".includes(a.symbol) && owner[i + 1] === b)
      transfer(edit(i + 1), edit(i), bass, onset * .5);
  }
  return out;
}
