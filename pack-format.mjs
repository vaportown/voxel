export const MAX_PACK_BYTES = 4 * 1024 * 1024;

// Two context models, three controller layers, and the spectral basis.
const wide = 657 * 128 + 129 * 96 + 97 * 40;
const floats = 2 * wide + 61 * 32 + 33 * 17 + 61 * 40 + 17 * 40;
const widths = {
  2: [312, 80, 64, 40],
  3: [324, 80, 64, 40],
  4: [376, 112, 96, 40],
};

function requireValid(ok) {
  if (!ok) throw Error("Invalid Voxel voice pack.");
}

// No v1 key or string value can contain these delimiters. Bound allocation
// before JSON.parse, then compare the colon count with the validated fields
// to catch duplicate keys, including escaped spellings of the same key.
function budget(text) {
  let containers = 0,
    commas = 0,
    fields = 0;
  for (let i = 0; i < text.length; i++) {
    switch (text[i]) {
      case "[":
      case "{":
        requireValid(++containers <= 256);
        break;
      case ",":
        requireValid(++commas <= 131072);
        break;
      case ":":
        requireValid(++fields <= 44);
        break;
    }
  }
  return fields;
}

function array(values, length) {
  return Array.isArray(values) && values.length === length;
}

function packedWeights(packed) {
  requireValid(
    typeof packed === "string" &&
      packed.length === 4 * Math.ceil((floats * 4) / 3),
  );
  const raw = atob(packed);
  requireValid(raw.length === floats * 4 && btoa(raw) === packed);
  const word = new DataView(new ArrayBuffer(4));
  for (let i = 0; i < raw.length; i += 4) {
    for (let j = 0; j < 4; j++) word.setUint8(j, raw.charCodeAt(i + j));
    requireValid(Math.abs(word.getFloat32(0, true)) <= 16);
  }
}

// The loader authenticates the original bytes before calling this decoder.
export function decodePack(bytes) {
  requireValid(
    bytes instanceof Uint8Array &&
      bytes.byteLength > 0 &&
      bytes.byteLength <= MAX_PACK_BYTES,
  );
  const text = new TextDecoder("utf-8", {
    fatal: true,
    ignoreBOM: true,
  }).decode(bytes);
  let fields = budget(text);
  const pack = JSON.parse(text);
  function shape(value, ...keys) {
    requireValid(
      value &&
        typeof value === "object" &&
        !Array.isArray(value) &&
        Object.keys(value).length === keys.length &&
        keys.every((key) => Object.hasOwn(value, key)),
    );
    fields -= keys.length;
  }
  function model(value, version) {
    shape(value, "version", "layers");
    requireValid(value.version === version && array(value.layers, 3));
    const sizes = widths[version];
    for (const [i, layer] of value.layers.entries()) {
      shape(layer, "s", "w", "b");
      const { s, w, b } = layer;
      requireValid(Number.isFinite(s) && s > 0 && s <= 1);
      requireValid(
        array(w, sizes[i] * sizes[i + 1]) &&
          w.every((v) => Number.isInteger(v) && Math.abs(v) <= 127),
      );
      requireValid(
        array(b, sizes[i + 1]) &&
          b.every((v) => Number.isFinite(v) && Math.abs(v) < 100),
      );
    }
  }

  const heads = ["speech", "singing"].filter((key) => Object.hasOwn(pack, key));
  requireValid(heads.length);
  shape(pack, "format", "id", "revision", "language", ...heads);
  requireValid(
    pack.format === "voxel-voice-v1" &&
      typeof pack.id === "string" &&
      /^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/.test(pack.id) &&
      Number.isSafeInteger(pack.revision) &&
      pack.revision > 0 &&
      typeof pack.language === "string" &&
      /^[a-zA-Z]{2,3}(?:-[a-zA-Z]{4})?(?:-[a-zA-Z]{2}|-[0-9]{3})?$/.test(
        pack.language,
      ),
  );
  if (heads.includes("speech")) {
    shape(pack.speech, "prior", "packed", "joint");
    const { prior, packed, joint } = pack.speech;
    model(prior, 4);
    // Three stages per phone. The first 17 phones are vowels.
    requireValid(
      array(joint, 47 * 3) &&
        joint.every(
          (row, i) =>
            array(row, 7) &&
            row.every(
              (db) =>
                Number.isFinite(db) && Math.abs(db) <= (i < 17 * 3 ? 3 : 5),
            ),
        ),
    );
    packedWeights(packed);
  }
  if (heads.includes("singing")) {
    shape(pack.singing, "song", "speech");
    model(pack.singing.song, 3);
    model(pack.singing.speech, 2);
  }
  requireValid(fields === 0);
  return pack;
}
