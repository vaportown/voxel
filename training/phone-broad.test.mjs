import assert from "node:assert/strict";
import test from "node:test";
import { power } from "./phase-blend.mjs";
import { correctBroad, smooth } from "./phone-broad.mjs";

const flat = db => new Float32Array(40).fill(db);

test("half and full broad corrections on the rp2 and uv2 carriers", () => {
  assert.deepEqual(Object.keys(smooth), ["sm0", "sm1", "sm2", "sm3"]);
  const base = flat(-50), other = flat(-44);
  other[7] += 2;
  const rows = Object.values(smooth).map((config, i) => {
    assert.equal(config.pitch, "rp2");
    assert.equal(config.unvoiced, i < 2 ? undefined : 1);
    assert.equal(config.fraction, i % 2 ? 1 : .5);
    return correctBroad([base], [other], [1], config)[0];
  });
  assert.deepEqual(rows[0], rows[2]);
  assert.deepEqual(rows[1], rows[3]);
  const [half, full] = rows;
  // An isolated peak affects its neighbors and is smaller than the raw
  // difference. The dB contrast scales independently of the level match.
  assert.ok(full[7] > full[6] && full[6] > full[30] && full[7] - full[30] < 2);
  assert.ok(Math.abs(full[7] - full[30] - 2 * (half[7] - half[30])) < 1e-5);
  assert.deepEqual(correctBroad([base], [other], [1], { fraction: 0 }), [base]);
});

test("preserve stress, rests, and fine detail when only frame level differs", () => {
  const primary = flat(-47).map((db, i) => db + (i % 2 ? 7 : -7));
  const rest = flat(-120);
  const rows = [primary, rest], secondary = [primary.map(x => x + 13), null];
  const result = correctBroad(rows, secondary, [1, null], smooth.sm1);
  assert.deepEqual(result, rows);
});

test("limit every correction to 3 dB after matching frame power at the rails", () => {
  const edge = flat(-110);
  edge.set([0, -1, -6, -12], 9);
  const rows = [edge, flat(-50), flat(-110), flat(0)];
  const other = rows.map(row => row.map((_, i) => i % 4 ? -110 : 0));
  const saved = rows.concat(other).map(row => row.slice());
  for (const config of Object.values(smooth)) {
    const out = correctBroad(rows, other, rows.map(() => 1), config);
    assert.notDeepEqual(out[1], rows[1]);
    for (const [i, row] of out.entries()) {
      assert.ok(Math.abs(power(row) / power(rows[i]) - 1) < 1e-5);
      assert.ok(row.every((db, j) => db >= -110 && db <= 0 && Math.abs(db - rows[i][j]) <= 3.00001));
    }
  }
  assert.deepEqual(rows.concat(other), saved);
});

test("reject inconsistent inputs before combining predictions", () => {
  const row = flat(-40);
  assert.throws(() => correctBroad([row], [], [1], smooth.sm0), /matching/);
  assert.throws(() => correctBroad([row], [row], [], smooth.sm0), /matching/);
  for (const fraction of [-.1, 1.2, NaN, undefined])
    assert.throws(() => correctBroad([row], [row], [1], { fraction }), /fraction/);
  for (const bad of [null, [1], flat(NaN), flat(-120), flat(1)]) {
    assert.throws(() => correctBroad([bad], [row], [1], smooth.sm1), /40 active/);
    assert.throws(() => correctBroad([row], [bad], [1], smooth.sm1), /40 active/);
  }
});
