export const rate = 24000;
const tau = 2 * Math.PI;
const order = 24;

// A normalized acoustic lattice. Fit the first five resonance pairs and
// complete the upper spectrum with the modes of an approximately uniform
// duct. Step down the all-pole polynomial to get junction reflections.
// No anatomical area measurements are assumed.
export class Tract {
  a = new Float64Array(order + 1);
  tmp = new Float64Array(order + 1);
  k = new Float64Array(order + 1);
  delta = new Float64Array(order + 1);
  back = new Float64Array(order + 1);
  first = true;

  tune(f1, f2, f3, scale, open, steps) {
    let a = this.a,
      scratch = this.tmp;
    a[0] = 1;
    for (let i = 0; i < order / 2; i++) {
      const f =
        i === 0
          ? f1
          : i === 1
            ? f2
            : i === 2
              ? f3
              : i === 3
                ? 3530 * scale
                : i === 4
                  ? 4320 * scale
                  : 500 + i * 1000;
      const bw =
        (i === 0
          ? 72
          : i === 1
            ? 100
            : i === 2
              ? 148
              : i === 3
                ? 185
                : i === 4
                  ? 235
                  : 300 + i * 24) +
        open * 55;
      const r = Math.exp((-Math.PI * bw) / rate);
      const b = -2 * r * Math.cos((tau * f) / rate);
      const n = i * 2;
      a[n + 1] = a[n + 2] = 0;
      for (let j = n; j >= 0; j--) {
        a[j + 2] += a[j] * r * r;
        a[j + 1] += a[j] * b;
      }
    }
    // Each scattering operation preserves power. Interpolate reflection
    // coefficients inside (-1,1) even during rapid changes of vowel.
    for (let m = order; m > 0; m--) {
      const k = a[m];
      const denom = 1 - k * k;
      if (this.first) this.k[m] = k;
      this.delta[m] = (k - this.k[m]) / steps;
      for (let j = 1; j < m; j++) scratch[j] = (a[j] - k * a[m - j]) / denom;
      [a, scratch] = [scratch, a];
    }
    this.first = false;
  }

  tick(x) {
    for (let m = order; m > 0; m--) {
      const r = (this.k[m] += this.delta[m]);
      const pass = Math.sqrt(1 - r * r);
      const y = this.back[m - 1];
      this.back[m] = r * x + pass * y;
      x = pass * x - r * y;
    }
    this.back[0] = x;
    return x;
  }
}
