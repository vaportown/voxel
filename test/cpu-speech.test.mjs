import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import test from "node:test";
import { renderSpeech } from "../cpu-speech.mjs";
import { plan } from "../plan.mjs";
import { speech, renderSpeech as lazy } from "voxel/speech";
import { rate } from "../singer.mjs";
import { applyField, field, validateField } from "../training/field.mjs";

const work = process.env.VOXEL_CPU_WORK;
test("the browser DSP declarations match their evaluated sources", () => {
  execFileSync(process.execPath, ["tools/install-cpu.mjs", "--check", ...(work ? [work] : [])],
    { cwd: new URL("../", import.meta.url) });
});

test("CPU presets require a speech score within 30 seconds including lead", () => {
  const { line } = speech("/ti/.");
  const long = Array.from({ length: 3 }, () => [60, 10, line[0][2], line[0][3]]);
  for (const mode of ["source", "vc1", "toString", null, true, 1])
    assert.throws(() => renderSpeech(line, {}, mode), /sm2 or fd1/);
  for (const preset of ["sm2", "fd1"]) {
    assert.throws(() => renderSpeech([[60, .2, "ti"]], {}, preset), /speech score/);
    assert.throws(() => renderSpeech(long, {}, preset), /30 seconds/);
    assert.throws(() => renderSpeech(line, { breath: -1 }, preset));
  }
});

test("both voices reproduce the measured regression take on the same clock", () => {
  const { line } = speech("Mother says the soup is cold.");
  const before = structuredClone(line);
  const reference = renderSpeech(line);
  const fitted = renderSpeech(line, {}, "fd1");
  assert.deepEqual(line, before);
  // Samples from the archived Float32 renders, allowing small differences
  // in transcendental functions between JS engines and CPU architectures.
  for (const [pcm, samples, power] of [
    [reference, [.04711430, .03111199, .00547372, .02592355, .02361539,
      -.17012227, .05560116, -.01047501, -.11142851, -.08949912, -.22459479,
      -.00587609, -.05639146, -.00026181, .00010373, -.09853145, .07117356,
      .07075109, .00159174, -.01106777, .00053164], .00565417963],
    [fitted, [.05483325, .00746477, .00631546, .02042307, .02123375,
      -.17167842, .05199788, -.01149851, -.1120769, -.08169562, -.22843353,
      -.00805137, -.0490532, .00728473, .00011459, -.07716853, .07000617,
      .06535476, -.00199984, -.01046548, .00050310], .00603604400],
  ]) {
    assert.ok(pcm instanceof Float32Array);
    assert.equal(pcm.length, 45028);
    assert.ok(pcm.every(x => Math.abs(x) <= 1));
    assert.ok(Math.abs(pcm.reduce((s, x) => s + x*x, 0) / pcm.length - power) < 1e-7);
    for (const [i, expected] of samples.entries())
      assert.ok(Math.abs(pcm[5000 + i*2000] - expected) < 1e-5);
  }
  // The compact blockwise field filter has to agree at every sample.
  const model = validateField(JSON.parse(readFileSync(new URL("../training/field-model.json", import.meta.url))));
  assert.deepEqual(fitted, applyField(reference, plan(line), model, field.fd1));
});

const voice = { seed: 17, lead: .03, breath: .63, scale: .93, effort: .6, roughness: .7,
  curves: { scale: [[0, 1.1], [1, .84]] } };
test("voice controls and the seed survive separate takes", async () => {
  const { line } = speech("/taɪ/.");
  const before = structuredClone(voice);
  const pcm = renderSpeech(line, voice, "sm2");
  assert.deepEqual(pcm, await lazy(line, voice));
  assert.equal(pcm.length, Math.round(plan(line, voice.lead).seconds * rate));
  assert.deepEqual(pcm, renderSpeech(line, voice));
  assert.notDeepEqual(pcm, renderSpeech(line, { seed: voice.seed, lead: voice.lead }));
  assert.notDeepEqual(pcm, renderSpeech(line, { ...voice, seed: 12 }));
  assert.deepEqual(voice, before);
});

// Supply an extracted comparison to also test exact parity with the
// independent offline path, using inputs and weights outside the checkout.
if (work) test("CPU speech equals the frozen research renderer byte for byte", async () => {
  const { renderer } = await import("../training/shape-render.mjs");
  const reference = renderer(work);
  for (const [text, options] of [["/taɪ/, /bɑk/.", voice], ["/ɾə/ /l̩/.", { lead: 0 }]]) {
    const { line } = speech(text);
    for (const preset of ["sm2", "fd1"])
      assert.deepEqual(renderSpeech(line, options, preset), reference(preset, line, options));
  }
});
