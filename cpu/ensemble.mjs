import { controller, prepareWide } from "./acoustic.mjs";

function decode(packed) {
  if (typeof Uint8Array.fromBase64 === "function") {
    try {
      return Uint8Array.fromBase64(packed);
    } catch (error) {
      // Preserve the error that atob reports for malformed input.
      if (error instanceof SyntaxError)
        throw new DOMException(error.message, "InvalidCharacterError");
      throw error;
    }
  }
  const text = atob(packed);
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}

export function unpack(packed, amount) {
  return prepareEnsemble(packed)(amount);
}

export function prepareEnsemble(packed) {
  if (typeof packed !== "string")
    throw Error("Expected packed CPU speech weights");
  const bytes = decode(packed);
  if (bytes.length % 4) throw Error("Invalid CPU speech model size");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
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
    return prepareWide({ layers, lags: [2, 6, 12] });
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
  return (amount = 1.5) => ({
    dynamic: dynamic(),
    broad: broad(),
    adjust: controller(model, { family: "differentiable", amount }),
  });
}
