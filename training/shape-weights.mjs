// Both endpoints have the same initialization and units. Keep k4's
// pitch, contrast and split source fixed while changing the network.
export const weights = {
  wt0: { fraction: 0 },
  wt1: { fraction: .35 },
  wt2: { fraction: .7 },
  wt3: { fraction: 1, preserveHigh: true },
};

export function interpolate(parent, tuned, { fraction, preserveHigh = false }) {
  if (parent.lags.join() !== tuned.lags.join() ||
      parent.layers.length !== tuned.layers.length ||
      !(Number.isFinite(fraction) && fraction >= 0 && fraction <= 1))
    throw Error("Expected two related context models and a mixing fraction");
  const layers = parent.layers.map(({ w, b }, i) => {
    const target = tuned.layers[i];
    if (target.b.length !== b.length || target.w.length !== w.length || w.length % b.length)
      throw Error("Mismatched parameter shapes");
    const keep = preserveHigh && i === parent.layers.length - 1;
    // Leave the top 12 output filters at the original checkpoint.
    function mix(a, other) {
      const cutoff = keep ? a.length / b.length * (b.length - 12) : a.length;
      return a.map((v, j) => j >= cutoff || fraction === 0 ? v :
        fraction === 1 ? other[j] : v + fraction * (other[j] - v));
    }
    return { w: mix(w, target.w), b: mix(b, target.b) };
  });
  return { lags: [...parent.lags], layers };
}
