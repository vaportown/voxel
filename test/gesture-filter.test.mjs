import assert from "node:assert/strict";
import test from "node:test";
import { plan } from "../plan.mjs";
import { frames, gestureMix, shapeSpeech } from "../contour.mjs";
import { createVoice, renderVoice } from "../voice.mjs";
import { speech } from "../speech.mjs";
import { rate } from "../singer.mjs";
import model from "../contour-profile.mjs";

test("physical gestures keep non-silent model context without changing model widths", () => {
  for (const version of [1, 2, 3]) {
    for (const ipa of ["ɾɜʔ", "n̩", "m̩", "l̩", "ŋ̍", "ɛ̃ə"]) {
      const line = [[60, 0.4, ipa]];
      const score = plan(line);
      const active = new Set();
      let j = 0;
      for (const x of frames(line, 60, 0.2, score, version)) {
        const t = j++ / 100;
        const p = score.phones.find((p) => p.start <= t && p.end > t);
        if (!p) {
          assert.equal(x, null);
          continue;
        }
        active.add(p.symbol);
        assert.equal(x.length, [0, 210, 312, 324][version]);
        assert.equal(x[80], 0);
        assert.ok(x.slice(81, 119).includes(2));
        assert.ok(x.every(Number.isFinite));
      }
      assert.deepEqual(
        [...active],
        score.phones.map((p) => p.symbol),
      );
    }
  }
});

test("untrained articulation survives the streaming spectrum and matches offline output", () => {
  const { line } = speech("/bɜːd/ /ʔn̩/ /ɾã/.");
  const raw = renderVoice(line, {}, false);
  const stream = createVoice(line);
  const filtered = new Float32Array(stream.frames);
  for (let i = 0; i < filtered.length; i += 127)
    stream.read(filtered.subarray(i, i + 127));
  assert.deepEqual(filtered, shapeSpeech(line, raw, model));
  for (const p of plan(line).phones.filter((p) =>
    ["ʔ", "ɾ"].includes(p.symbol),
  )) {
    const a = Math.ceil(p.start * rate),
      b = Math.floor(p.end * rate);
    assert.ok(b - a > 10);
    assert.deepEqual(filtered.slice(a, b), raw.slice(a, b));
  }
  assert.notDeepEqual(filtered, raw);
});

test("the filter preserves held nasal vowels and recovers on both sides", () => {
  const line = [
    [60, 0.1, "i"],
    [60, 0.12, "ãɪ"],
    [62, 0.1, "-"],
    [60, 0.1, "u"],
  ];
  const score = plan(line);
  const mix = gestureMix(score.phones);
  assert.equal(mix(0.25 * rate), 1);
  for (let i = 0.3 * rate; i < 0.52 * rate; i++)
    assert.ok(Math.abs(mix(i) - 0.2) < 1e-6);
  assert.equal(mix(0.54 * rate), 1);
  assert.equal(gestureMix(plan([[60, 0.5, "min"]]).phones), undefined);
  for (const filter of [false, true, "sung"]) {
    const plain = line.map(([m, d, s]) => [m, d, s.replace("̃", "")]);
    const audio = renderVoice(line, {}, filter),
      baseline = renderVoice(plain, {}, filter);
    assert.equal(audio.length, baseline.length);
    const at = Math.round(0.4 * rate);
    assert.ok(
      audio
        .slice(at, at + 480)
        .some((x, i) => Math.abs(x - baseline[at + i]) > 0.005),
    );
  }
});
