import assert from "node:assert/strict";
import test from "node:test";
import { residualCarrier, residuals } from "./flow-residual.mjs";

test("the linear prediction residual removes predictable ringing and preserves gaps", () => {
  const carrier = new Float32Array(4800);
  for (let i = 100; i < 4500; i++)
    carrier[i] = .96 * carrier[i - 1] + (i % 137 === 0 ? .2 : 0);
  const saved = carrier.slice();
  const phones = [{ start: .01, end: .08, voice: 1 }, { start: .08, end: .1, voice: 0 },
    { start: .1, end: .17, voice: 1 }];
  const energy = a => a.reduce((s, x) => s + x * x, 0);
  for (const cfg of Object.values(residuals)) {
    const out = residualCarrier({ carrier, phones }, cfg);
    assert.ok(out.every(Number.isFinite));
    assert.deepEqual(out.slice(1920, 2400), carrier.slice(1920, 2400));
    assert.deepEqual(out.slice(4080), carrier.slice(4080));
    assert.ok(energy(out.slice(500, 1600)) < .3 * energy(carrier.slice(500, 1600)));
    const copy = carrier.slice();
    copy.fill(.35, 0, 2400);
    assert.deepEqual(residualCarrier({ carrier: copy, phones }, cfg).slice(2400), out.slice(2400));
  }
  assert.deepEqual(carrier, saved);
  assert.throws(() => residualCarrier({ carrier, phones }, { order: 25, amount: 1 }));
});
