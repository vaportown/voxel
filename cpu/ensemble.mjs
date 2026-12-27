import { controller, predictWide } from "./acoustic.mjs";

export function unpack(packed, amount = 1.5) {
  if (typeof packed !== "string")
    throw Error("Expected packed CPU speech weights");
  const bytes = Uint8Array.from(atob(packed), (c) => c.charCodeAt(0));
  if (bytes.length % 4) throw Error("Invalid CPU speech model size");
  const view = new DataView(bytes.buffer);
  let data = new Float32Array(bytes.length / 4);
  for (let i = 0; i < data.length; i++) {
    data[i] = view.getFloat32(i * 4, true);
    if (!Number.isFinite(data[i])) throw Error("Invalid CPU speech weight");
  }
  let offset = 0;
  function vector(n) {
    const start = offset;
    offset += n;
    return data.subarray(start, offset);
  }
  const matrix = (rows, columns) =>
    Array.from({ length: rows }, () => vector(columns));
  function wide() {
    const widths = [656, 128, 96, 40];
    const layers = widths
      .slice(1)
      .map((n, i) => ({ w: vector(n * widths[i]), b: vector(n) }));
    return predictWide({ layers, lags: [2, 6, 12] });
  }
  const dynamic = wide(),
    broad = wide();
  // Controller views only need the tail. Release the two unpacked networks.
  data = data.slice(offset);
  offset = 0;
  const layers = [
    [32, 60],
    [17, 32],
    [40, 60],
  ].map(([m, n]) => ({
    w: matrix(m, n),
    b: vector(m),
  }));
  const model = { layers, basis: matrix(17, 40), harmonics: 12 };
  if (offset !== data.length) throw Error("Invalid CPU speech model size");
  const adjust = controller(model, { family: "differentiable", amount });
  return { dynamic, broad, adjust };
}
