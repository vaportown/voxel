import test from "node:test";
import assert from "node:assert/strict";
import { parseScore } from "../score.mjs";
import { singVariants } from "./lab-song.mjs";
import { correct, measure } from "./phase-song.mjs";
import { filters, subtract } from "./lyric.mjs";
import { renderLyric } from "./lyric-replay.mjs";

test("replay reproduces the experiment with a rest, tie, and two registers", () => {
  const line = parseScore("@120 G3 sing R:.5 G4 me A4 home G4 -");
  const base = singVariants(line).speechCore.pcm;
  const { cycles, groups } = measure(line);
  const upper = correct(base, cycles, groups, "upper");
  const selected = subtract(upper, cycles, groups, filters.lowNotch);
  assert.notDeepEqual(upper, selected);
  assert.deepEqual(renderLyric(line), selected);
  const full = subtract(upper, cycles, groups, { ...filters.lowNotch, lowDepth: 1 });
  assert.deepEqual(renderLyric(line, "fullDepth"), full);
  assert.notDeepEqual(selected, full);
  assert.throws(() => renderLyric(line, "missing"));
});
