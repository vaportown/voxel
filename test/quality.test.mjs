import { test } from "node:test";
import assert from "node:assert/strict";
import { render, rate, presets } from "../singer.mjs";
import { speech } from "../speech.mjs";
import {
  createVoice,
  renderVoice,
  sourceVoice,
  candidates,
  selected,
} from "../voice.mjs";
import { audit } from "../training/quality-audit.mjs";

test("speech filter on a song preserves the original breathy sustain", () => {
  const line = [[60, 0.8, "ɑ"]];
  const dry = render(line, presets.hush);
  const pcm = renderVoice(line, presets.hush, true);
  const span = (x) => x.slice(Math.round(0.51 * rate), Math.round(0.68 * rate));
  assert.ok(span(dry).every((x, i) => x === pcm[i + Math.round(0.51 * rate)]));
});

test("the dry tap keeps physical nasality and syllabic consonants with a glottal carrier", () => {
  const { line } = speech("/ɑ̃/ /n̩/ /ɜː/.");
  const voice = { breath: 0.75 };
  const dry = render(line, voice);
  const stream = sourceVoice(line, voice, "pulse");
  let checked = 0;
  while (stream.read(new Float32Array(180))) {
    for (
      let i = 0;
      i < stream.dry.length && stream.start + i < dry.length;
      i++
    ) {
      if (stream.start + i < 0) continue;
      assert.equal(stream.dry[i], dry[stream.start + i]);
      checked++;
    }
  }
  assert.ok(checked > dry.length);
});

test("the four controls change distinct acoustic measurements with learned filters enabled", () => {
  for (const mode of ["classic", "contacts", "source", "sung"]) {
    const { neutral, breath, roughness, effort, scale } = audit(mode);
    assert.ok(
      breath.correlation2T < neutral.correlation2T - 0.1,
      mode + " aspiration",
    );
    assert.ok(
      roughness.alternateCycles > neutral.alternateCycles + 0.15,
      mode + " alternating pulses",
    );
    assert.ok(
      roughness.correlation2T > breath.correlation2T + 0.1,
      mode + " periodicity",
    );
    assert.ok(
      effort.trebleToBassDb > neutral.trebleToBassDb + 2,
      mode + " effort",
    );
    assert.ok(scale.centroidHz < neutral.centroidHz - 5, mode + " formants");
  }
});

test("all candidate streams keep length, filter latency, and block parity for changing controls", () => {
  const { line } = speech("Hi. Yes.");
  const voice = {
    lead: 0.01,
    curves: {
      effort: [
        [0, 0.2],
        [2, 0.93],
      ],
      scale: [
        [0, 0.85],
        [2, 1.12],
      ],
      breath: [
        [0, 0.19],
        [2, 0.96],
      ],
      roughness: [
        [0, 0.8],
        [2, 0.1],
      ],
    },
  };
  for (const method of candidates) {
    const stream = sourceVoice(line, voice, method);
    const pcm = new Float32Array(stream.frames);
    const full = sourceVoice(line, voice, method);
    const whole = new Float32Array(full.frames);
    full.read(whole);
    for (let i = 0; i < pcm.length; i += 73) {
      stream.read(pcm.subarray(i, i + 73));
      assert.ok(stream.source.position - stream.position <= 720);
    }
    assert.deepEqual(pcm, whole);
    if (method === selected)
      assert.deepEqual(pcm, renderVoice(line, voice, "source"));
    assert.ok(pcm.every((x) => Number.isFinite(x) && Math.abs(x) <= 1));
    assert.equal(stream.read(new Float32Array(3)), 0);
  }
  assert.throws(() => sourceVoice(line, {}, "bad"), /Unknown/);
  assert.throws(() => createVoice([[55, 0.1, "ɑ"]], {}, "source"), /speech/);
});
