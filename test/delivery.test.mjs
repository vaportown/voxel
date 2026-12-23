import assert from "node:assert/strict";
import test from "node:test";
import { speech } from "../speech.mjs";
import { deliveryModes, phrase } from "../prosody.mjs";
import timing from "../timing.mjs";
import rhythm from "../rhythm.mjs";
import weights from "../delivery-profile.mjs";
import { challenge } from "../training/challenge.mjs";
import { prepare } from "../training/phones.mjs";
import { renderVoice } from "../voice.mjs";

const text = "Were the lights too bright for the kids?";
const line = (delivery, opts) => speech(text, { delivery, ...opts }).line;
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-10);

test("the public speech API plays the same plans as the delivery benchmark", () => {
  for (const row of challenge()) {
    const { tokens, mark } = prepare(row);
    for (const [delivery, mix] of Object.entries(deliveryModes)) {
      const expected = phrase(
        tokens,
        mark,
        { pitch: 175, speed: 1, expression: 1, rhythm: 1 },
        timing,
        rhythm,
        delivery === "classic" ? null : { ...weights, ...mix },
      );
      assert.deepEqual(speech(row.text, { delivery }).line, expected);
    }
  }
});

test("pitch and timing are separable with a continuous pitch at every boundary", () => {
  const basic = line("classic"),
    both = line("full"),
    half = line("half");
  const pitch = line("pitch"),
    timing = line("timing");
  assert.deepEqual(basic, speech(text).line);
  assert.notDeepEqual(pitch, basic);
  assert.notDeepEqual(timing, basic);
  for (const [i, [center, , ipa, g]] of both.entries()) {
    assert.equal(ipa, basic[i][2]);
    assert.equal(center, g.pitch[1]);
    assert.equal(g.gain, basic[i][3].gain);
    assert.deepEqual(g.pitch, pitch[i][3].pitch);
    assert.deepEqual(basic[i][3].pitch, timing[i][3].pitch);
    if (i) assert.equal(g.pitch[0], both[i - 1][3].pitch[2]);
    for (const f of [(x) => x[1], (x) => x[3].onset, (x) => x[3].coda]) {
      close(f(timing[i]), f(both[i]));
      close(f(pitch[i]), f(basic[i]));
      close(f(basic[i]) + f(both[i]), 2 * f(half[i]));
    }
    g.pitch.forEach((k, j) =>
      close(k + basic[i][3].pitch[j], 2 * half[i][3].pitch[j]),
    );
  }
});

test("manual intonation takes precedence and timing respects rhythm, speed, and length", () => {
  for (const intonation of ["rise", "fall", "level", "fall-rise"]) {
    assert.deepEqual(
      line("full", { intonation }),
      line("timing", { intonation }),
    );
  }
  assert.deepEqual(line("full", { rhythm: 0 }), line("pitch", { rhythm: 0 }));
  const fast = line("full", { speed: 1.25, pitch: 220, expression: 0 });
  for (const [i, n] of line("full").entries()) {
    close(n[1], 1.25 * fast[i][1]);
    assert.deepEqual(fast[i][3].pitch, [57, 57, 57]);
  }
  function duration(ipa) {
    const [, d, , { onset, coda }] = speech(ipa, { delivery: "full" }).line[0];
    return d - onset - coda;
  }
  close(duration("/biːt/"), 1.5 * duration("/bit/"));
  for (const delivery of [null, 1, [], "constructor", "unknown"])
    assert.throws(() => line(delivery), /Delivery/);
});

test("learned speech renders finite, distinct samples with explicit syllables", () => {
  const render = (delivery) =>
    renderVoice(speech("/hə.ˈloʊ/ /ʔn̩/ /bɜːd/.", { delivery }).line);
  const pcm = render("full");
  assert.ok(pcm.every(Number.isFinite) && pcm.some((x) => Math.abs(x) > 0.02));
  assert.notDeepEqual(pcm, render("classic"));
});
