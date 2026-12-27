import assert from "node:assert/strict";
import test from "node:test";
import { unpack } from "../cpu/ensemble.mjs";
import * as english from "../english-speech.mjs";

const { packed } = english.default;
const x = new Float32Array(376).fill(0.03);
const spectrum = new Float32Array(40).fill(-44);

function outputs({ dynamic, broad, adjust }) {
  const row = spectrum.slice();
  adjust(row, x);
  return [dynamic([x], [spectrum], 1), broad([x], [spectrum], 1), row];
}

test("native and fallback decoding keep the same weights and reject damaged models", () => {
  const native = Uint8Array.fromBase64;
  let calls = 0;
  // Node 22 lacks fromBase64. Use an offset view to exercise the byte range.
  function decode(input) {
    calls++;
    if (native) return native(input);
    const bytes = Buffer.from(atob(input), "latin1");
    const padded = new Uint8Array(bytes.length + 2);
    padded.set(bytes, 1);
    return padded.subarray(1, -1);
  }
  try {
    let reference;
    const bytes = Buffer.from(packed, "base64");
    for (const method of [undefined, decode]) {
      Uint8Array.fromBase64 = method;
      const actual = outputs(unpack(packed));
      reference ??= actual;
      assert.deepEqual(actual, reference);
      assert.throws(() => unpack(null), /Expected packed/);
      assert.throws(() => unpack("!"), { name: "InvalidCharacterError" });
      for (const count of [1, 4])
        assert.throws(() => unpack(bytes.subarray(count).toString("base64")), /size/);
      assert.throws(() => unpack(Buffer.concat([bytes, Buffer.alloc(4)]).toString("base64")), /size/);
      for (const [offset, value] of [[0, NaN], [bytes.length - 4, Infinity]]) {
        const bad = Buffer.from(bytes);
        bad.writeFloatLE(value, offset);
        assert.throws(() => unpack(bad.toString("base64")), /weight/);
      }
    }
    assert.ok(calls > 0);
  } finally {
    if (native) Uint8Array.fromBase64 = native;
    else delete Uint8Array.fromBase64;
  }
});

test("English speech and Studio share only the packed model, with independent scratch and controllers", () => {
  const sizes = [656 * 128, 128 * 96, 96 * 40];
  const Float32 = Float32Array, Float64 = Float64Array;
  const matrices = [], sums = [];
  function measure(create) {
    globalThis.Float32Array = class extends Float32 {
      constructor(...args) {
        super(...args);
        if (sizes.includes(args[0])) matrices.push(this.length);
      }
    };
    globalThis.Float64Array = class extends Float64 {
      constructor(...args) {
        super(...args);
        sums.push(this.length);
      }
    };
    try {
      return create();
    } finally {
      globalThis.Float32Array = Float32;
      globalThis.Float64Array = Float64;
    }
  }
  const speech = measure(() => english.englishEnsemble());
  const studio = measure(() => english.englishEnsemble(1));
  assert.deepEqual(matrices, [...sizes, ...sizes]);
  assert.deepEqual(sums, Array(4).fill([128, 96, 40]).flat());
  const a = outputs(speech), b = outputs(studio);
  assert.deepEqual(a.slice(0, 2), b.slice(0, 2));
  assert.notDeepEqual(a[2], b[2]);
  assert.deepEqual(outputs(speech), a);
  // A separate pack with the same bytes owns its own networks.
  matrices.length = 0;
  assert.deepEqual(outputs(measure(() => unpack(packed))), a);
  assert.deepEqual(matrices, [...sizes, ...sizes]);
});
