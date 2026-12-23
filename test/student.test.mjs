import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import profile from "../contour-profile.mjs";
import { contextDimensions, frames } from "../contour.mjs";
import { render } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { trainingRows, writeStudent } from "../training/student.mjs";

test("student files match dry speech and every runtime feature hop", (t) => {
  const work = mkdtempSync(join(tmpdir(), "voxel-student-"));
  t.after(() => rmSync(work, { recursive: true, force: true }));
  const corpus = trainingRows();
  assert.equal(corpus.length, 240);
  assert.ok(corpus.every((row) => !row.split || row.split === "train"));
  const { text } = corpus[0];
  writeStudent(work, [corpus[0]]);
  const read = (name) => readFileSync(join(work, name));
  const { line } = speech(text);
  const dry = render(line);
  const count = Math.ceil(dry.length / 240);
  assert.deepEqual(JSON.parse(read("student.json")), {
    ...profile,
    inputs: contextDimensions,
    rows: [{ text, samples: dry.length, frames: count }],
  });
  assert.deepEqual(read("fit-0-dry.f32"), Buffer.from(dry.buffer));
  const data = read("fit-0-features.f32");
  assert.equal(data.length, count * contextDimensions * 4);
  const empty = new Float32Array(contextDimensions);
  let offset = 0;
  for (const x of frames(line, count, 0.2, undefined, 2)) {
    const actual = data.subarray(offset, offset + empty.byteLength);
    assert.deepEqual(actual, Buffer.from((x ?? empty).buffer));
    offset += empty.byteLength;
  }
});
