import assert from "node:assert/strict";
import test from "node:test";
import { balanceRelease } from "../releases.mjs";
import { carrier } from "../singing-core.mjs";
import { rate } from "../singer.mjs";

const frame = (t) => Math.round(t * rate);

test("a missing lip release recovers below the velar release at either end of a note", () => {
  function recovered(ipa) {
    const source = carrier([[60, 0.48, ipa]], { seed: 73, lead: 0.16, vibrato: 0 });
    const p = source.score.phones.find((p) => p.burst);
    const start = frame(p.start), end = frame(p.end);
    const muted = source.pcm.slice().fill(0, start, end);
    const y = balanceRelease(muted.slice(), source);
    assert.deepEqual(y.subarray(0, start + 1), muted.subarray(0, start + 1));
    assert.deepEqual(y.subarray(end - 1), muted.subarray(end - 1));
    // First differences weight high frequencies. Dividing by energy
    // makes this insensitive to turning down the entire burst.
    let high = 0, energy = 0;
    for (let i = start + 1; i < end; i++) {
      high += (y[i] - y[i - 1]) ** 2;
      energy += y[i] ** 2;
    }
    assert.ok(energy / (end - start) > 1e-5);
    return high / energy;
  }
  assert.ok(recovered("pɪ") < recovered("kɪ") * 0.5);
  assert.ok(recovered("æp") < recovered("æk") * 0.5);
});

test("zero strength and a silent lip carrier leave the input alone", () => {
  const source = carrier([[60, 0.48, "pɪ"]], { seed: 73 });
  const p = source.score.phones.find((p) => p.burst);
  const muted = source.pcm.slice().fill(0, frame(p.start), frame(p.end));
  assert.deepEqual(balanceRelease(muted.slice(), source, 0), muted);
  const silent = { ...source, pcm: new Float32Array(muted.length) };
  assert.deepEqual(balanceRelease(muted.slice(), silent), muted);
});
