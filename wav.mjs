import { rate } from "./tract.mjs";

export function wav(pcm) {
  const bytes = new Uint8Array(44 + pcm.length * 2);
  const view = new DataView(bytes.buffer);
  const label = (at, s) => bytes.set(new TextEncoder().encode(s), at);
  label(0, "RIFF");
  view.setUint32(4, bytes.length - 8, true);
  label(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, 2 * rate, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  label(36, "data");
  view.setUint32(40, bytes.length - 44, true);
  for (let i = 0; i < pcm.length; i++) {
    if (!Number.isFinite(pcm[i])) throw Error("Nonfinite output");
    view.setInt16(
      44 + i * 2,
      Math.round(Math.max(-1, Math.min(1, pcm[i])) * 32767),
      true,
    );
  }
  return bytes;
}
