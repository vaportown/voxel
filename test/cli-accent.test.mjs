import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { speech } from "../speech.mjs";
import { renderVoice } from "../voice.mjs";
import { wav } from "../wav.mjs";

function workspace(t) {
  const dir = mkdtempSync(join(tmpdir(), "voxel-accent-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function take(dir, cli, name, args, error) {
  const script = fileURLToPath(new URL("../" + cli + ".mjs", import.meta.url));
  const out = join(dir, name + ".wav");
  const result = spawnSync(process.execPath, [script, ...args, "--out", out], {
    encoding: "utf8",
  });
  if (error) {
    assert.equal(result.status, 1);
    assert.match(result.stderr, error);
    assert.equal(existsSync(out), false);
    return;
  }
  assert.equal(result.status, 0, result.stderr);
  return readFileSync(out);
}

test("speak --accent us changes dictionary words and keeps explicit IPA", (t) => {
  const dir = workspace(t);
  const flags = ["--accent", "us", "--speed", "1.6", "--no-contour"];
  const word = take(dir, "speak", "word", ["sing", ...flags]);
  const explicit = take(dir, "speak", "ipa", ["/sɪŋ/", ...flags]);
  const expected = (ipa) =>
    Buffer.from(wav(renderVoice(speech(ipa, { speed: 1.6 }).line, {}, false)));
  assert.deepEqual(word, expected("/sɪ̃ŋ/"));
  assert.deepEqual(explicit, expected("/sɪŋ/"));
  assert.ok(!word.equals(explicit));
});

test("sing --accent gb respects an IPA override in the same score", (t) => {
  const actual = take(workspace(t), "sing", "mixed", [
    "@240 C4:.5 hear D4:.5 /hɪɹ/",
    "--accent",
    "gb",
  ]);
  const expected = renderVoice([
    [60, 0.125, "hɪə"],
    [62, 0.125, "hɪɹ"],
  ]);
  assert.deepEqual(actual, Buffer.from(wav(expected)));
});

test("invalid accent values fail before either CLI writes a file", (t) => {
  const dir = workspace(t);
  for (const [cli, input] of [["speak", "hi"], ["sing", "@240 C4 sing"]]) {
    take(dir, cli, cli, [input, "--accent", "uk"], /Accent must be/);
  }
});

test("album IPA plays as supplied and cannot be overridden with --accent", (t) => {
  const dir = workspace(t);
  const album = join(dir, "score.json");
  const notes = [[0, 0.2, 72, 67, 60, 55, "hɪɹ", "hear"]];
  writeFileSync(album, JSON.stringify({ phrases: [{ notes }] }));
  const args = ["--album", album, "--part", "1"];
  const expected = renderVoice([[67, 0.2, "hɪɹ"]], { lead: 0 });
  assert.deepEqual(
    take(dir, "sing", "album", args),
    Buffer.from(wav(expected)),
  );
  take(dir, "sing", "conflict", [...args, "--accent", "gb"], /Omit --accent/);
});

test("speak can combine phrasing and contrast and rejects incompatible filters", (t) => {
  const dir = workspace(t);
  const args = ["Hi.", "--delivery", "timing", "--clarity", "combined"];
  const pcm = renderVoice(
    speech("Hi.", { delivery: "timing" }).line,
    {},
    "combined",
  );
  assert.deepEqual(take(dir, "speak", "learned", args), Buffer.from(wav(pcm)));
  take(dir, "speak", "bypass", [...args, "--no-contour"], /speech filter/);
  take(dir, "speak", "bad", ["Hi.", "--clarity", "sung"], /Clarity/);
});
