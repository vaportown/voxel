// Analyze a local 24 kHz mono f32le conversion of the VocalSet file in RESEARCH.md.
import { readFileSync } from "node:fs";
import { harmonics } from "./harmonics.mjs";
import { render } from "../singer.mjs";
const bytes = readFileSync(process.argv[2]);
const ref = new Float32Array(
  bytes.buffer,
  bytes.byteOffset,
  bytes.byteLength / 4,
);
for (const [start, f] of [
  [0.8, 266],
  [3.2, 529],
  [5.6, 719],
]) {
  function measure(y, t) {
    const rows = Array.from({ length: 6 }, (_, i) => {
      const pos = Math.round(24000 * t) + i * 4800;
      if (y.length < pos + 2400) throw Error("Incomplete VocalSet tone");
      return harmonics(y.subarray(pos, pos + 2400), f, 10);
    });
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    return [
      mean(rows.map((x) => x.pitch)).toFixed(2),
      rows[0].db
        .map((_, j) => Math.round(mean(rows.map((x) => x.db[j]))))
        .join(" "),
    ];
  }
  const y = render([[69 + 12 * Math.log2(f / 440), 1.7, "ɑ"]], { vibrato: 0 });
  console.log("f6", ...measure(ref, start));
  console.log("Voxel", ...measure(y, 0.5));
}
