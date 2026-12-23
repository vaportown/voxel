import { decodePack, MAX_PACK_BYTES } from "./pack-format.mjs";
import { registerPack } from "./pack-state.mjs";
import { renderPack } from "./pack-render.mjs";

const signatureBytes = 64;
const maxBytes = signatureBytes + MAX_PACK_BYTES;

function copyBytes(source, limit) {
  if (source instanceof ArrayBuffer) source = new Uint8Array(source);
  if (!(source instanceof Uint8Array) || source.byteLength > limit)
    throw TypeError("Expected bounded voice pack bytes.");
  // Buffer.slice() can alias the caller's memory. Take a snapshot before
  // handing anything to Web Crypto, even for a view into a larger buffer.
  return new Uint8Array(source);
}

async function readResponse(response) {
  if (!response.ok || !response.body) {
    // A cloned body may wait for its other reader to finish. Reject
    // immediately even if that reader is waiting on verification.
    void response.body?.cancel().catch(() => {});
    throw Error("Voice pack download failed with status " + response.status);
  }
  const reader = response.body.getReader();
  try {
    const bytes = new Uint8Array(maxBytes);
    let offset = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return bytes.subarray(0, offset);
      if (!(value instanceof Uint8Array) || value.length > maxBytes - offset) {
        void reader.cancel().catch(() => {});
        throw RangeError("Voice pack exceeds the download limit.");
      }
      bytes.set(value, offset);
      offset += value.length;
    }
  } finally {
    reader.releaseLock();
  }
}

function makePack({ id, revision, language }, model) {
  const modes = ["speech", "singing"].filter((mode) => !model || model[mode]);
  async function run(mode, line, voice, preset) {
    if (!modes.includes(mode))
      throw Error("Voice pack does not support " + mode + ".");
    return renderPack(mode, model?.[mode], line, voice, preset);
  }
  return registerPack(
    {
      id,
      revision,
      language,
      modes: Object.freeze(modes),
      renderSpeech: (line, voice, preset) => run("speech", line, voice, preset),
      renderSinging: (line, voice, preset) =>
        run("singing", line, voice, preset),
    },
    model,
  );
}

// The English data is covered by the package's own distribution channel.
// Each renderer loads only when selected, just like an external voice.
export const english = makePack(
  { id: "english", revision: 1, language: "en" },
  null,
);

// A .vxp is a 64-byte ECDSA P-256 signature followed by the exact UTF-8
// payload it covers. Trust the public key pinned by the app, never a key
// provided inside the downloaded file. Pin a specific release too.
export async function loadVoicePack(source, { publicKey, id, revision }) {
  if (
    typeof id !== "string" ||
    !id ||
    !Number.isSafeInteger(revision) ||
    revision < 1
  )
    throw TypeError("Pin a voice pack ID and a positive revision.");
  const spki = copyBytes(publicKey, 256);
  const bytes =
    typeof Response !== "undefined" && source instanceof Response
      ? await readResponse(source)
      : copyBytes(source, maxBytes);
  if (bytes.byteLength <= signatureBytes) throw Error("Truncated voice pack.");
  const key = await crypto.subtle.importKey(
    "spki",
    spki,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["verify"],
  );
  const payload = bytes.subarray(signatureBytes);
  const verified = await crypto.subtle.verify(
    { name: "ECDSA", hash: "SHA-256" },
    key,
    bytes.subarray(0, signatureBytes),
    payload,
  );
  if (!verified) throw Error("Invalid voice pack signature.");
  const model = decodePack(payload);
  if (model.id !== id || model.revision !== revision)
    throw Error("Unexpected voice pack ID or revision.");
  return makePack(model, model);
}
