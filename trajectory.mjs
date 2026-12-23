// Spectral envelope transfer at 24 kHz. Both passes use the same
// centered 30 ms Hann window, sampled every 10 ms with zero padding.
const size = 1024,
  width = 720,
  hop = 240,
  bands = 40;
const tau = 2 * Math.PI;
const hann = Float64Array.from(
  { length: width },
  (_, i) => 0.5 - 0.5 * Math.cos((tau * i) / width),
);
const cosine = Float64Array.from({ length: size / 2 }, (_, i) =>
  Math.cos((tau * i) / size),
);
const sine = Float64Array.from(cosine, (_, i) => Math.sin((tau * i) / size));
const reversed = new Uint16Array(size);
for (let i = 1; i < size; i++)
  reversed[i] = (reversed[i >> 1] >> 1) | ((i & 1) * (size >> 1));

function fft(re, im, inverse = false) {
  for (let i = 0; i < size; i++) {
    const j = reversed[i];
    if (i < j) {
      const r = re[i],
        m = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = r;
      im[j] = m;
    }
  }
  for (let h = 1; h < size; h *= 2) {
    const step = size / (2 * h);
    for (let base = 0; base < size; base += 2 * h) {
      for (let j = 0; j < h; j++) {
        const a = base + j,
          b = a + h;
        const c = cosine[j * step],
          s = (inverse ? 1 : -1) * sine[j * step];
        const r = c * re[b] - s * im[b],
          m = s * re[b] + c * im[b];
        re[b] = re[a] - r;
        im[b] = im[a] - m;
        re[a] += r;
        im[a] += m;
      }
    }
  }
}

// Each bin contributes to two adjacent triangular bands. Above 10 kHz,
// carry the final gain to Nyquist without including those bins in the fit.
const left = new Uint8Array(size / 2 + 1);
const fraction = new Float64Array(left.length);
const total = new Float64Array(bands);
const lastBin = Math.floor((10000 * size) / 24000);
for (let k = 0; k < left.length; k++) {
  const mel = Math.log1p((k * 24000) / size / 700) / Math.log1p(10000 / 700);
  const index = (bands - 1) * Math.min(1, mel);
  const j = Math.min(bands - 2, Math.floor(index));
  left[k] = j;
  fraction[k] = index - j;
  if (k <= lastBin) {
    total[j] += 1 - fraction[k];
    total[j + 1] += fraction[k];
  }
}

function frame(input, start, re, im, db) {
  re.fill(0);
  im.fill(0);
  for (
    let i = Math.max(0, -start);
    i < Math.min(width, input.length - start);
    i++
  )
    re[i] = input[start + i] * hann[i];
  fft(re, im);
  measure(re, im, db);
}

function measure(re, im, db) {
  db.fill(0);
  for (let k = 0; k <= lastBin; k++) {
    const j = left[k],
      w = fraction[k];
    const power = (re[k] ** 2 + im[k] ** 2) * (k ? 4 : 1);
    db[j] += (1 - w) * power;
    db[j + 1] += w * power;
  }
  // Mean bin power relative to a full-scale sinusoid. Hann gain is 1/2.
  for (let j = 0; j < bands; j++)
    db[j] =
      10 * Math.log10(Math.max(1e-12, db[j] / total[j] / (width / 2) ** 2));
}

export function analyze(pcm) {
  if (!pcm.every(Number.isFinite)) throw Error("Expected finite PCM");
  const re = new Float64Array(size),
    im = new Float64Array(size);
  const spectra = [];
  for (let center = 0; center < pcm.length; center += hop) {
    const db = new Float32Array(bands);
    frame(pcm, center - width / 2, re, im, db);
    spectra.push(db);
  }
  return spectra;
}

function transfer(input, start, target, amount, re, im, db, project = false) {
  if (target?.length !== bands || !target.every(Number.isFinite))
    throw Error("Expected 40 finite dB values per frame");
  const silent = amount === 1 && target.every((d) => d <= -120);
  if (!silent) {
    frame(input, start, re, im, db);
    // Adjacent triangular filters share FFT bins. An interpolated gain
    // rarely yields the requested powers in both bands. Re-measure the
    // actual bins, then correct the remaining error without another FFT.
    for (let pass = 0; pass < (project ? 3 : 1); pass++) {
      if (pass) measure(re, im, db);
      for (let j = 0; j < bands; j++) {
        const correction = target[j] - db[j];
        db[j] = pass
          ? Math.max(-6, Math.min(6, correction))
          : Math.max(-120, Math.min(60, correction)) * amount;
      }
      for (let k = 0; k <= size / 2; k++) {
        const j = left[k],
          w = fraction[k];
        const gain = 10 ** ((db[j] + w * (db[j + 1] - db[j])) / 20);
        re[k] *= gain;
        im[k] *= gain;
        if (k > 0 && k < size / 2) {
          re[size - k] = re[k];
          im[size - k] = -im[k];
        }
      }
    }
    fft(re, im, true);
  }
  return silent;
}

function limit(x) {
  return Math.abs(x) <= 0.9
    ? x
    : Math.sign(x) * (0.9 + 0.1 * Math.tanh((Math.abs(x) - 0.9) * 10));
}

// A coherent noise floor supplies excitation in missing frequency bins.
class Excitation {
  seed = 521;
  add(x, amount) {
    this.seed = (Math.imul(1664525, this.seed) + 1013904223) | 0;
    return x + (this.seed / 2147483648) * 0.0002 * amount;
  }
}

export function reconstruct(pcm, spectra, amount = 1, mix) {
  if (!Number.isFinite(amount) || amount < 0 || amount > 1)
    throw Error("Use an envelope amount from 0 to 1");
  if (!pcm.every(Number.isFinite)) throw Error("Expected finite PCM");
  if (!amount) return new Float32Array(pcm);
  if (spectra.length !== Math.ceil(pcm.length / hop))
    throw Error("Expected one envelope per 240 samples");
  const re = new Float64Array(size),
    im = new Float64Array(size);
  const db = new Float64Array(bands);
  const out = new Float32Array(pcm.length),
    norm = new Float32Array(pcm.length);
  const floor = new Excitation(),
    input = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) input[i] = floor.add(pcm[i], amount);
  for (let n = 0; n < spectra.length; n++) {
    const target = spectra[n],
      start = n * hop - width / 2;
    const silent = transfer(input, start, target, amount, re, im, db);
    for (
      let i = Math.max(0, -start);
      i < Math.min(width, pcm.length - start);
      i++
    ) {
      const k = start + i;
      if (!silent) out[k] += (re[i] * hann[i]) / size;
      norm[k] += hann[i] ** 2;
    }
  }
  for (let i = 0; i < out.length; i++) {
    const wet = limit(out[i] / norm[i]);
    if (mix) {
      const a = mix(i);
      out[i] = a === 0 ? pcm[i] : a * wet + (1 - a) * pcm[i];
    } else out[i] = wet;
  }
  return out;
}

// At most one 30 ms window ahead of playback. Once the current window
// has been summed, the next window cannot affect its first hop. The final
// window releases its entire tail, including a partial last hop.
export class SpectralStream {
  position = 0;
  ready = 0;
  start = -width / 2 - hop;
  loaded = 0;
  ended = false;
  floor = new Excitation();
  input = new Float32Array(width);
  sum = new Float32Array(width);
  norm = new Float32Array(width);
  re = new Float64Array(size);
  im = new Float64Array(size);
  db = new Float64Array(bands);

  constructor(source, targets, mix, project = false) {
    if (
      !Number.isSafeInteger(source?.frames) ||
      source.frames < 0 ||
      typeof source.read !== "function" ||
      typeof targets?.next !== "function"
    )
      throw Error("Expected a PCM source and envelope iterator");
    this.frames = source.frames;
    this.source = source;
    this.targets = targets;
    this.mix = mix;
    this.project = project;
    if (mix) this.dry = new Float32Array(width);
  }

  advance() {
    const { input, sum, norm } = this;
    this.start += hop;
    this.dry?.copyWithin(0, hop);
    input.copyWithin(0, hop).fill(0, width - hop);
    sum.copyWithin(0, hop).fill(0, width - hop);
    norm.copyWithin(0, hop).fill(0, width - hop);
    // A short read can be followed by more data. After EOF, pad a
    // truncated source with silence to its declared frame count.
    const end = Math.min(this.frames, this.start + width);
    while (this.loaded < end) {
      const begin = this.loaded - this.start;
      const block = input.subarray(begin, end - this.start);
      const paired = this.dry && this.source.readPair && !this.ended;
      const count = this.ended
        ? 0
        : paired
          ? this.source.readPair(
              block,
              this.dry.subarray(begin, begin + block.length),
            )
          : this.source.read(block);
      if (!Number.isInteger(count) || count < 0 || count > block.length)
        throw Error("Invalid PCM source read count");
      if (count === 0) this.ended = true;
      const length = count || block.length;
      for (let i = 0; i < length; i++) {
        const x = this.ended ? 0 : block[i];
        if (!Number.isFinite(x)) throw Error("Expected finite PCM");
        if (this.dry && !paired) this.dry[begin + i] = x;
        block[i] = this.floor.add(x, 1);
      }
      this.loaded += length;
    }

    const target = this.targets.next();
    if (target.done) throw Error("Missing envelope frame");
    const silent = transfer(
      input,
      0,
      target.value,
      1,
      this.re,
      this.im,
      this.db,
      this.project,
    );
    for (let i = 0; i < width; i++) {
      if (!silent) sum[i] += (this.re[i] * hann[i]) / size;
      norm[i] += hann[i] ** 2;
    }
    const next = this.start + hop;
    this.ready = next + width / 2 >= this.frames ? this.frames : next;
  }

  read(out) {
    const n = Math.min(out.length, this.frames - this.position);
    for (let i = 0; i < n; i++, this.position++) {
      while (this.position >= this.ready) this.advance();
      const k = this.position - this.start;
      const wet = limit(this.sum[k] / this.norm[k]);
      if (this.mix) {
        const a = this.mix(this.position);
        out[i] = a === 0 ? this.dry[k] : a * wet + (1 - a) * this.dry[k];
      } else out[i] = wet;
    }
    out.fill(0, n);
    return n;
  }
}
