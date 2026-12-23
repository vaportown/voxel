// Input is one predicted log spectrum every 10 ms. Each stream keeps its
// own running mean of earlier predictions, before enhancement.
const bands = 40;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

export function enhancer(spectral = 0, temporal = 0) {
  for (const x of [spectral, temporal])
    if (!Number.isFinite(x) || x < 0 || x > 1)
      throw Error("Use spectral and temporal amounts from 0 to 1.");
  if (!spectral && !temporal) return (db) => db;

  const mean = new Float32Array(bands);
  let ready = false;
  return (db) => {
    if (db.length !== bands || !db.every(Number.isFinite))
      throw Error("Expected 40 finite dB values per frame.");
    const out = new Float32Array(db);
    if (db.every((x) => x <= -90)) {
      ready = false;
      return out;
    }
    for (let i = 0; i < bands; i++) {
      const x = db[i];
      // Subtract a triangular average across seven mel bands. Extend
      // the endpoint values so a flat spectrum stays flat at its edges.
      let smooth = 4 * x;
      for (let k = 1; k <= 3; k++)
        smooth +=
          (4 - k) * (db[Math.max(0, i - k)] + db[Math.min(bands - 1, i + k)]);
      const peak = clamp(0.65 * (x - smooth / 16), -5, 5);
      const change = ready ? clamp(0.4 * (x - mean[i]), -5, 5) : 0;
      mean[i] = ready ? mean[i] + 0.28 * (x - mean[i]) : x;

      // Fade out corrections at the noise floor. Never boost a band
      // above -18 dB, even when both controls favor the same transient.
      const weight = clamp((x + 90) / 25, 0, 1);
      const headroom = clamp(-18 - x, 0, 5);
      const gain = clamp(spectral * peak + temporal * change, -5, headroom);
      out[i] = x + weight * gain;
    }
    ready = true;
    return out;
  };
}
