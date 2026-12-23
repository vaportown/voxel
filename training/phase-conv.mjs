// One temporal convolution per dilation. Each flat weight matrix packs
// three 64-channel taps in chronological order, matching phase_conv.py.
const channels = 64;
const silence = new Float32Array(channels);

function project(layer, input, output, residual) {
  const { w, b } = layer;
  let k = 0;
  for (let j = 0; j < b.length; j++) {
    let v = b[j];
    for (let i = 0; i < input.length; i++) v += w[k++] * input[i];
    output[j] = residual ? residual[j] + v / (1 + Math.exp(-v)) : v;
  }
}

export function predictDilated({ layers, dilations }) {
  if (dilations.join() !== "1,2,4,8,1" || layers.length !== dilations.length + 2)
    throw Error("Expected five temporal convolutions");
  const params = layers.map(({ w, b }, i) => {
    const first = i === 0, last = i === layers.length - 1;
    const width = first ? 416 : last ? channels : 3 * channels;
    if (b.length !== (last ? 40 : channels) || w.length !== width * b.length ||
        !w.every(Number.isFinite) || !b.every(Number.isFinite))
      throw Error("Invalid temporal weights");
    return { w: Float32Array.from(w), b: Float32Array.from(b) };
  });
  const input = new Float32Array(416), taps = new Float32Array(3 * channels);
  const delta = new Float32Array(40);
  return (inputs, previous, gain) => {
    if (inputs.length !== previous.length || !Number.isFinite(gain))
      throw Error("Expected matching temporal frames and a finite gain");
    const result = previous.slice();
    let start = 0;
    while (start < inputs.length) {
      if (!inputs[start]) {
        start++;
        continue;
      }
      // Work on whole runs, so a wide tap cannot jump over a rest.
      let end = start;
      while (inputs[end]) end++;
      const buffers = () => Array.from({ length: end - start }, () => new Float32Array(channels));
      let hidden = buffers(), next = buffers();
      for (let j = 0; j < hidden.length; j++) {
        const i = start + j, row = previous[i];
        if (inputs[i].length !== 376 || row.length !== 40)
          throw Error("Expected contact features and 40 bands");
        input.set(inputs[i]);
        for (let k = 0; k < 40; k++) input[376 + k] = (row[k] + 60) / 20;
        project(params[0], input, hidden[j], silence);
      }
      for (const [layer, d] of dilations.entries()) {
        for (let j = 0; j < hidden.length; j++) {
          taps.set(hidden[j - d] ?? silence);
          taps.set(hidden[j], channels);
          taps.set(hidden[j + d] ?? silence, channels * 2);
          project(params[layer + 1], taps, next[j], hidden[j]);
        }
        [hidden, next] = [next, hidden];
      }
      for (let j = 0; j < hidden.length; j++) {
        const i = start + j;
        project(params.at(-1), hidden[j], delta);
        result[i] = previous[i].map((v, k) => Math.max(-110, Math.min(0, v + 20 * gain * delta[k])));
      }
      start = end;
    }
    return result;
  };
}
