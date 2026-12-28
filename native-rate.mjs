// A symmetric windowed sinc centered on the requested source instant.
// There is no delay to compensate in the lip-sync or note clock.
const rate = 24000,
  phases = 256;

export function resample(pcm, sampleRate) {
  if (!Number.isFinite(sampleRate) || sampleRate < 8000 || sampleRate > 192000)
    throw RangeError("Use a sample rate from 8000 through 192000 Hz.");
  if (sampleRate === rate) return pcm;
  const output = new Float32Array(Math.round((pcm.length * sampleRate) / rate));
  const cutoff = Math.min(1, sampleRate / rate);
  const radius = Math.ceil(16 / cutoff);
  function makeKernel(p) {
    const kernel = new Float64Array(radius * 2);
    let sum = 0;
    for (let k = 0; k < kernel.length; k++) {
      const x = k - radius + 1 - p / phases;
      const a = Math.PI * x * cutoff;
      const window = 0.5 + 0.5 * Math.cos((Math.PI * x) / radius);
      sum += kernel[k] = window * (a ? Math.sin(a) / a : 1);
    }
    for (let k = 0; k < kernel.length; k++) kernel[k] /= sum;
    return kernel;
  }
  // A double-rate device uses only the integer and half-sample phases.
  // Both read the same window, including at the clipped edges.
  if (sampleRate === rate * 2) {
    const even = makeKernel(0), odd = makeKernel(phases / 2);
    for (let i = 0; i < pcm.length; i++) {
      const start = i - radius + 1;
      const end = Math.min(even.length, pcm.length - start);
      let a = 0, b = 0;
      for (let k = Math.max(0, -start); k < end; k++) {
        const sample = pcm[start + k];
        a += sample * even[k];
        b += sample * odd[k];
      }
      output[2 * i] = Math.max(-1, Math.min(1, a));
      output[2 * i + 1] = Math.max(-1, Math.min(1, b));
    }
    return output;
  }
  const kernels = Array.from({ length: phases }, (_, p) => makeKernel(p));
  for (let i = 0; i < output.length; i++) {
    const pos = Math.round((i * rate * phases) / sampleRate);
    const start = Math.floor(pos / phases) - radius + 1;
    const kernel = kernels[pos % phases];
    let sum = 0;
    const end = Math.min(kernel.length, pcm.length - start);
    for (let k = Math.max(0, -start); k < end; k++)
      sum += pcm[start + k] * kernel[k];
    output[i] = Math.max(-1, Math.min(1, sum));
  }
  return output;
}
