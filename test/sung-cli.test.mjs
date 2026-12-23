import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseScore } from "../score.mjs";
import { presets, render } from "../singer.mjs";
import { renderVoice } from "../voice.mjs";
import { wav } from "../wav.mjs";

const cli = fileURLToPath(new URL("../sing.mjs", import.meta.url));

function workspace(t) {
  const dir = mkdtempSync(join(tmpdir(), "voxel-sung-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function take(dir, name, ...args) {
  const out = join(dir, name);
  execFileSync(process.execPath, [cli, ...args, "--out", out]);
  return readFileSync(out);
}

test("sing preserves the default render and applies --contour on request", (t) => {
  const dir = workspace(t);
  const score = "@180 G3:.5 sing B3:.5 - G3 home";
  const line = parseScore(score);
  const voice = { ...presets.hush, seed: 42 };
  const args = [score, "--voice", "hush", "--set", '{"seed":42}'];
  const baseline = take(dir, "baseline.wav", ...args);
  assert.deepEqual(baseline, Buffer.from(wav(render(line, voice))));
  const filtered = take(dir, "filtered.wav", ...args, "--contour");
  assert.equal(filtered.length, baseline.length);
  assert.ok(!filtered.equals(baseline));
  assert.deepEqual(filtered, Buffer.from(wav(renderVoice(line, voice, true))));
});

test("sing --contour keeps album part selection and zero lead", (t) => {
  const dir = workspace(t);
  const album = join(dir, "score.json");
  const notes = [[0, 0.25, 72, 67, 60, 55, "laɪt"]];
  writeFileSync(album, JSON.stringify({ phrases: [{ notes }] }));
  const data = take(
    dir,
    "part.wav",
    "--album",
    album,
    "--part",
    "2",
    "--contour",
  );
  const expected = renderVoice([[60, 0.25, "laɪt"]], { lead: 0 }, true);
  assert.deepEqual(data, Buffer.from(wav(expected)));
});

test("the singing profile renders tied IPA and rejects mixed filter options", (t) => {
  const dir = workspace(t);
  const score = "@180 D4 /t͡ʃɛə/ B3 - G3 /d͡ʒɔɪ/";
  const song = parseScore(score);
  const actual = take(dir, "sung.wav", score, "--sung");
  const expected = renderVoice(song, {}, "sung");
  assert.deepEqual(actual, Buffer.from(wav(expected)));
  assert.notDeepEqual(expected, renderVoice(song, {}, true));
  assert.throws(
    () => take(dir, "bad.wav", score, "--sung", "--contour"),
    /Choose either/,
  );
});
