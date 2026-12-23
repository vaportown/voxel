// Compare the same scores in both source trees on one runtime. Hash
// float samples before WAV quantization, including rests and tails.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { renderVoice } from "../voice.mjs";
import { grid } from "./lyric.mjs";
import { renderLyric } from "./lyric-replay.mjs";

const reference = resolve(process.argv[2]);
assert.notEqual(reference, resolve("."));
const load = name => import(pathToFileURL(resolve(reference, name)));
const voice = await load("voice.mjs");
const lyric = await load("training/lyric-replay.mjs");
const old = await load("training/lyric.mjs");
const panel = grid("lyric-landing");
assert.deepEqual(panel, old.grid("lyric-landing"));
assert.equal(panel.length, 48);
const pairs = {
  default: [renderVoice, voice.renderVoice],
  sung: [renderVoice, voice.renderVoice].map(fn => line => fn(line, {}, "sung")),
  ...Object.fromEntries(["lowNotch", "fullDepth", "fullEntry"].map(name =>
    [name, [renderLyric, lyric.renderLyric].map(fn => line => fn(line, name))])),
};
const digest = samples => {
  assert.ok(samples instanceof Float32Array && samples.some(Boolean) && samples.every(x => Math.abs(x) <= 1));
  return createHash("sha256").update(samples).digest("hex");
};
const rows = [];
for (const { line, text, ms, pitch } of panel) {
  const hashes = {};
  for (const [name, [trial, baseline]] of Object.entries(pairs)) {
    const expected = digest(baseline(structuredClone(line)));
    hashes[name] = digest(trial(structuredClone(line)));
    assert.equal(hashes[name], expected, [name, text, ms, pitch].join(" "));
  }
  rows.push({ text, ms, pitch, hashes });
}
console.log(JSON.stringify({ commit: process.env.GITHUB_SHA, rows }));
