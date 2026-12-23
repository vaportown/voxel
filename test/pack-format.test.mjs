import assert from "node:assert/strict";
import test from "node:test";
import { decodePack, MAX_PACK_BYTES } from "../pack-format.mjs";
import speech from "../english-speech.mjs";
import singing from "../english-singing.mjs";

const meta = { format: "voxel-voice-v1", id: "open-1", revision: 1, language: "en-US" };
const bytes = text => new TextEncoder().encode(text);
const decode = data => decodePack(bytes(JSON.stringify({ ...meta, ...data })));

test("decode either English head or both without changing the weights", () => {
  for (const heads of [{ speech }, { singing }, { speech, singing }])
    assert.deepEqual(decode(heads), { ...meta, ...heads });
  const changed = structuredClone(singing);
  changed.song.layers[0].w[0] = 17;
  const fixture = { id: "a".repeat(64), language: "zh-Hant-TW", revision: Number.MAX_SAFE_INTEGER, singing: changed };
  assert.deepEqual(decode(fixture).singing, changed);
});

test("bound UTF-8 JSON and reject ambiguous keys and non-data fields", () => {
  const json = JSON.stringify({ ...meta, singing });
  const exact = bytes(json.padEnd(MAX_PACK_BYTES));
  assert.equal(MAX_PACK_BYTES, 4 * 1024 * 1024);
  assert.equal(decodePack(exact).id, meta.id);
  const large = new Uint8Array(MAX_PACK_BYTES + 1).fill(32);
  large.set(exact);
  for (const input of [
    json, exact.buffer, large, new Uint8Array(), Uint8Array.of(0xff, 0xfe),
    bytes("[".repeat(5000) + "]".repeat(5000)), bytes(json.slice(0,-1)),
    bytes(json.replace('"id"', '"id":"shadow","\\u0069d"')),
    bytes(json.replace('"version"', '"version":0,"version"')),
    bytes(json.replace('"layers"', '"__proto__":{},"layers"')),
    bytes(json.replace('"s"', '"module":"extra","s"')),
  ]) assert.throws(() => decodePack(input));
});

test("enforce the header and require at least one complete model", () => {
  assert.throws(() => decode({}));
  for (const bad of [
    { id: "" }, { id: "-open" }, { id: "open-" }, { id: "Open" }, { id: "a".repeat(65) },
    { language: ["en"] }, { language: "en_US" }, { language: "eng-x" },
    { revision: "1" }, { revision: 0 }, { revision: 1.5 }, { revision: 2**53 },
    { format: "voxel-voice-v2" }, { extra: true }, { singing: null },
    { singing: { song: singing.song } }, { speech: null }, { speech: {} },
  ]) assert.throws(() => decode({ singing, ...bad }));
});

test("check version, exact hidden widths, signed weights, scales, and biases", () => {
  const { song } = singing;
  const [first, ...rest] = song.layers;
  for (const bad of [
    { version: 2 }, { layers: rest }, { layers: [first, ...rest, first] },
    ...[
      { s: 0 }, { s: 1.01 }, { s: "1" }, { w: first.w.slice(1) },
      { b: first.b.slice(1) }, { b: [100, ...first.b.slice(1)] },
      { w: [128, ...first.w.slice(1)] }, { w: [0.5, ...first.w.slice(1)] },
    ].map(patch => ({ layers: [{ ...first, ...patch }, ...rest] })),
  ]) assert.throws(() => decode({ singing: { ...singing, song: { ...song, ...bad } } }));
  assert.throws(() => decode({ singing: { ...singing, speech: song } }));
  assert.throws(() => decode({ speech: { ...speech, prior: song } }));
});

test("check seven gains per stage and the separate vowel and consonant caps", () => {
  const joint = structuredClone(speech.joint);
  const verify = () => decode({ speech: { ...speech, joint } });
  joint[50][0] = -3;
  joint[51][0] = 5;
  verify();
  joint[50][0] = -3.001;
  assert.throws(verify);
  joint[50][0] = 0;
  joint[51][0] = 5.001;
  assert.throws(verify);
  joint[51].pop();
  joint[51][0] = 0;
  assert.throws(verify);
  assert.throws(() => decode({ speech: { ...speech, joint: speech.joint.slice(1) } }));
});

test("packed data requires canonical base64 and bounded little-endian floats", () => {
  const { packed } = speech;
  const verify = data => decode({ speech: { ...speech, packed: data } });
  for (const data of [packed.slice(4), packed.slice(0, -3) + "B==", "!" + packed.slice(1)])
    assert.throws(() => verify(data));
  for (const value of [NaN, Infinity, -17]) {
    const head = new Uint8Array(6);
    new DataView(head.buffer).setFloat32(0, value, true);
    assert.throws(() => verify(btoa(String.fromCharCode(...head)) + packed.slice(8)));
  }
});
