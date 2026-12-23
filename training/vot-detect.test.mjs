import assert from "node:assert/strict";
import test from "node:test";
import { detect } from "./vot-detect.mjs";

// The nominal 86 ms release and 104 ms vowel boundary do not mark the
// planted landmarks. A preceding voiced sound ends inside the search.
function example(hz, lag, { gain = 1, seed = 33, pulse = .13, jet = .1, air = .022 } = {}) {
  const event = { start: .045, release: .086, finish: .104, vowelStart: .104, vowelEnd: .245 };
  const noise = () => {
    seed = (Math.imul(seed, 1664525)+1013904223)|0;
    return seed/2147483648;
  };
  const burst = 79, voice = burst + lag;
  const pcm = Float32Array.from({ length: 6000 }, (_, i) => {
    const t = i/24;
    const phase = 2*Math.PI*(t-voice)*hz/1000;
    if (t < 50) return gain*.08*Math.sin(phase);
    if (t < burst) return gain*.0004*noise();
    if (t < voice) return gain*(jet*Math.exp(-(t-burst)/1.4)+air)*noise();
    return gain*(pulse*(Math.sin(phase)+.35*Math.sin(phase*2))+.002*noise());
  });
  return { pcm, event, voice, burst };
}

test("recover burst and voicing separately at several pitches, levels and delays", () => {
  for (const hz of [105, 165, 240, 310]) for (const lag of [10, 25, 50, 75]) {
    for (const gain of [.08, 1]) {
      const { pcm, event, voice, burst } = example(hz, lag, { gain, seed: hz + lag });
      const original = pcm.slice();
      const result = detect(pcm, event);
      assert.ok(result, String([hz, lag, gain]));
      assert.ok(Math.abs(result.burst-burst) <= 1);
      assert.ok(Math.abs(result.voice-voice) <= 2);
      assert.ok(Math.abs(result.lag-lag) <= 3);
      assert.equal(result.lag, result.voice-result.burst);
      assert.deepEqual(pcm, original);
    }
  }
});

test("landmarks follow the waveform instead of the release prior", () => {
  const { pcm, event } = example(200, 47);
  const initial = detect(pcm, event);
  assert.ok(initial);
  assert.deepEqual(detect(pcm, { ...event, release: .068 }), initial);
  const shifted = new Float32Array(pcm.length+480);
  shifted.set(pcm, 480);
  const later = Object.fromEntries(Object.entries(event).map(([k, v]) => [k, v+.02]));
  assert.deepEqual(detect(shifted, later),
    { burst: initial.burst+20, voice: initial.voice+20, lag: initial.lag });
});

test("reject silence, missing burst, missing voicing, and incomplete clocks", () => {
  for (const options of [{ gain: 0 }, { jet: 0, air: 0 }, { pulse: 0 }]) {
    const { pcm, event } = example(180, 53, options);
    assert.equal(detect(pcm, event), null);
  }
  const { pcm, event } = example(180, 53);
  assert.equal(detect(pcm.subarray(0, 2400), event), null);
  assert.equal(detect(pcm, { ...event, start: .12 }), null);
  assert.equal(detect(pcm, { ...event, release: NaN }), null);
});
