import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { rate } from "../singer.mjs";

// Projection on a sine/cosine basis over a Hann window. Search only in
// a small interval around a known score pitch. No speech pitch tracking.
export function harmonics(data, expected, count = 12) {
  const x = Float64Array.from(
    data,
    (s, i) => s * (1 - Math.cos((2 * Math.PI * i) / (data.length - 1))),
  );
  function power(hz) {
    const w = (2 * Math.PI * hz) / rate,
      c = 2 * Math.cos(w);
    let a = 0,
      b = 0;
    for (let i = 0; i < x.length; i++) {
      const next = x[i] + c * a - b;
      b = a;
      a = next;
    }
    return ((a * a + b * b - c * a * b) * 2) / (x.length * x.length);
  }
  let pitch = expected,
    best = 0;
  for (let i = -60; i <= 60; i++) {
    const f = expected * 2 ** (i / 1200);
    const p = power(f) + power(2 * f) + power(3 * f);
    if (p > best) {
      best = p;
      pitch = f;
    }
  }
  const amps = Array.from({ length: count }, (_, i) =>
    Math.sqrt(power(pitch * (i + 1))),
  );
  const norm = Math.hypot(...amps);
  if (!norm) throw Error("Silent window");
  return { pitch, db: amps.map((a) => 20 * Math.log10(a / norm)) };
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [, , file, start, hz] = process.argv;
  const pcm = readFileSync(file);
  const pos = Math.round(Number(start) * rate);
  const data = new Float32Array(
    pcm.buffer,
    pcm.byteOffset,
    pcm.byteLength / 4,
  ).subarray(pos, pos + rate * 0.1);
  if (data.length !== rate * 0.1 || !(hz >= 65 && hz <= 1050))
    throw Error(
      "Usage: node tools/harmonics.mjs mono24k.f32 seconds fundamentalHz",
    );
  const { pitch, db } = harmonics(data, Number(hz), 10);
  console.log(
    pitch.toFixed(2) + " Hz, H1..H10 dB relative to combined RMS",
    db.map((x) => x.toFixed(1)).join(" "),
  );
}
