import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { frames } from "../contour.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { alignedRows, cachedRows } from "./labial-cache.mjs";

// A rest splits the first sentence. The second contains both positions of /p/.
const rows = [{ text: "/a/, /i/." }, { text: "Pip.", lexicon: [["pip", ["P", "IH1", "P"]]] }];
function fixture() {
  const data = [], expected = [];
  for (const [i, row] of rows.entries()) {
    const { line } = speech(row.text, { dictionary: row.lexicon ? new Map(row.lexicon) : null });
    const score = plan(line), count = Math.ceil(Math.round(score.seconds * 24000) / 240);
    const inputs = [...frames(line, count, score.lead, score, 4)];
    const targets = inputs.map((input, j) => {
      if (!input) return null;
      const t = j * .01;
      const p = score.phones.find(q => q.start <= t && t < q.end);
      const kind = i === 0 ? 0 : p.burst ? 4 : p.symbol === "p" ? 3 :
        Number(Math.min(t - p.start, p.end - t) < .03);
      const bands = Float32Array.from({ length: 40 }, (_, k) => -120 + i * 10 + j / 2 + k);
      data.push(...input, ...bands, kind, i, j + 1);
      return bands;
    });
    expected.push({ score, inputs, targets });
  }
  return { data: Float32Array.from(data), expected };
}

test("restore silent positions and retain raw aligned bands on the original clock", () => {
  const { data, expected } = fixture();
  const actual = [...alignedRows(rows, data)];
  assert.deepEqual(actual, expected);
  const first = actual[0].targets;
  assert.ok(first.slice(first.findIndex(Boolean), first.findLastIndex(Boolean)).includes(null));
  assert.ok(first.find(Boolean)[0] < -105);
  for (const { inputs, targets } of actual) {
    assert.equal(inputs.find(Boolean).buffer, data.buffer);
    assert.equal(targets.find(Boolean).buffer, data.buffer);
  }
});

test("reject shifts, damaged features, invalid targets, and missing or extra records", () => {
  const { data } = fixture();
  const check = buffer => [...alignedRows(rows, buffer)];
  for (const column of [0, 375, 376, 415, 416, 417, 418]) {
    const bad = data.slice();
    if (column === 376 || column === 415) bad[column] = NaN;
    else bad[column] += 1;
    assert.throws(() => check(bad), /features|spectrum/);
  }
  assert.throws(() => check(data.slice(1)), /complete/);
  assert.throws(() => check(data.slice(0, -419)), /features/);
  assert.throws(() => check(data.slice(419)), /features/);
  assert.throws(() => check(Float32Array.from([...data, ...data.slice(0, 419)])), /trailing/);
  assert.throws(() => [...alignedRows(rows.toReversed(), data)], /features/);
});

test("check the coverage plan before interpreting any pronunciation or cached frame", t => {
  const work = mkdtempSync(join(tmpdir(), "labial-cache-"));
  t.after(() => rmSync(work, { recursive: true }));
  mkdirSync(join(work, "cache"));
  writeFileSync(join(work, "cache/plan.json"), "[]");
  assert.throws(() => cachedRows(work).next(), /plan\.json/);
});
