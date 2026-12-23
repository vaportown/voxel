import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { adaptive, effects, panel } from "./vot-context.mjs";
import { drills, grid } from "./vot-fit.mjs";
import { events } from "./vot.mjs";

test("cross the three factors independently with unseen words and one eligible onset", () => {
  const rows = panel();
  const prior = new Set(drills().map(r => r.input.slice(0,-1).split(" ").find(w => w.includes("ˈ"))));
  assert.equal(new Set(rows.map(r => r.input)).size,120);
  for (const row of rows) {
    assert.ok(!prior.has(row.input.slice(0,-1).split(" ").at(-1)));
    assert.deepEqual(events(plan(speech(row.text).line)).map(e => e.stop), [row.stop]);
    assert.equal(row.mark,row.text.at(-1));
    row.target = 45 + (row.preceding === "si" ? 0 : 10) + (row.mark === "." ? 0 : -3);
    row.sm2 = 55;
  }
  assert.deepEqual(effects(rows),{preceding:{pairs:60,target:10,sm2:0},
    suffix:{pairs:60,target:0,sm2:0},mark:{pairs:60,target:-3,sm2:0}});
  rows[0].sm2 = null;
  assert.equal(effects(rows).suffix.pairs,59);
  assert.throws(() => effects(rows.slice(0,-1)),/condition/);
});

test("adaptive selection retains the original on ties or missing measurements", () => {
  const marks = grid.map(() => null);
  assert.equal(adaptive("p",marks),0);
  marks[0] = { lag: 39 };
  marks[3] = { lag: 39 };
  assert.equal(adaptive("p",marks),0);
  marks[4] = { lag: 45 };
  assert.equal(adaptive("p",marks),4);
});
