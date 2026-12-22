// A case stores three notes and their successor as signed bytes.
// In interval mode each note is measured from the last heard pitch.
function encode(notes, relative) {
  if (notes.some(n => !Number.isInteger(n) || n < 36 || n > 84))
    throw Error("Expected MIDI pitches from 36 to 84");
  const anchor = relative ? notes[2] : 0;
  return notes.map(n => n - anchor);
}

export function fit(tunes, relative) {
  const rows = [];
  for (const tune of tunes) {
    if (tune.length < 4) throw Error("Need at least four notes");
    for (let i = 3; i < tune.length; i++)
      rows.push(...encode(tune.slice(i - 3, i + 1), relative));
  }
  if (!rows.length || rows.length > 1024) throw Error("Expected 1 to 256 cases");
  return Int8Array.from(rows);
}

export function predict(model, context, relative) {
  if (context.length !== 3 || !model.length || model.length % 4)
    throw Error("Expected three notes and complete cases");
  const input = encode(context, relative);
  let best = Infinity;
  let next;
  for (let i = 0; i < model.length; i += 4) {
    let distance = 0;
    for (let j = 0; j < 3; j++) distance += Math.abs(input[j] - model[i + j]);
    // Keep the first example on a tie in either representation.
    if (distance < best) {
      best = distance;
      next = model[i + 3] + (relative ? context[2] : 0);
    }
  }
  return next;
}

// Three inputs, six tanh units, 25 possible outputs.
// Absolute targets span MIDI 55..79. Interval targets span -12..12.
export function network(relative) {
  const weights = new Float32Array(6 * 4 + 25 * 7);
  let seed = 17;
  for (let i = 0; i < weights.length; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    weights[i] = (seed / 2 ** 32 - 0.5) * 0.6;
  }
  const center = relative ? 0 : 67;
  function forward(row) {
    const x = row.slice(0, 3).map(n => (n - center) / 12);
    x.push(1);
    const dot = (start, values) =>
      values.reduce((sum, v, j) => sum + v * weights[start + j], 0);
    const h = Array.from({ length: 6 }, (_, i) => Math.tanh(dot(i * 4, x)));
    h.push(1);
    const logits = Array.from({ length: 25 }, (_, k) => dot(24 + k * 7, h));
    return { x, h, logits };
  }
  function train(cases) {
    const rows = [];
    for (let i = 0; i < cases.length; i += 4) {
      const row = Array.from(cases.slice(i, i + 4));
      if (row.length !== 4 || Math.abs(row[3] - center) > 12)
        throw Error("Target outside classifier range");
      rows.push(row);
    }
    if (!rows.length) throw Error("No training cases");
    for (let epoch = 0; epoch < 150; epoch++) {
      const step = 0.06 / (1 + epoch / 60);
      for (let i = rows.length - 1; i > 0; i--) {
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        const j = Math.floor(seed / 2 ** 32 * (i + 1));
        [rows[i], rows[j]] = [rows[j], rows[i]];
      }
      for (const row of rows) {
        const { x, h, logits } = forward(row);
        const max = Math.max(...logits);
        const exp = logits.map(v => Math.exp(v - max));
        const sum = exp.reduce((a, b) => a + b);
        const grad = Array(6).fill(0);
        for (let k = 0; k < 25; k++) {
          const delta = exp[k] / sum - Number(k === row[3] - center + 12);
          for (let j = 0; j < 7; j++) {
            const index = 24 + k * 7 + j;
            if (j < 6) grad[j] += weights[index] * delta;
            weights[index] -= step * delta * h[j];
          }
        }
        for (let j = 0; j < 6; j++)
          for (let i = 0; i < 4; i++)
            weights[4 * j + i] -= step * grad[j] * (1 - h[j] ** 2) * x[i];
      }
    }
  }
  function next(context) {
    if (context.length !== 3) throw Error("Expected three notes");
    const { logits } = forward(encode(context, relative));
    const index = logits.indexOf(Math.max(...logits));
    return (relative ? context[2] : center) + index - 12;
  }
  return { weights, train, next };
}
