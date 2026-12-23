import assert from "node:assert/strict";
import test from "node:test";
import { syllabics, vowel } from "../plan.mjs";
import { Singer, rate } from "../singer.mjs";

function read(singer) {
  const pcm = new Float32Array(singer.frames);
  assert.equal(singer.read(pcm), pcm.length);
  assert.ok(pcm.every(Number.isFinite));
  return pcm;
}

function powerAt(pcm, time) {
  const i = Math.round(time * rate);
  return pcm.subarray(i - 36, i + 36).reduce((sum, x) => sum + x * x, 0);
}

test("a tap keeps voicing through contact and a glottal stop closes the source", () => {
  const singer = new Singer(
    [
      [57, 0.05, "ɑ"],
      [57, 0.05, "ʔɑ"],
      [57, 0.05, "ɾɑ"],
    ],
    { lead: 0 },
  );
  const pcm = read(singer);
  const [first, glottal, , tap] = singer.score.phones;
  assert.ok(!glottal.burst && !tap.burst && !glottal.noise && !tap.noise);
  assert.ok(tap.end - tap.start < glottal.end - glottal.start);
  assert.equal(glottal.formants, first.formants);
  assert.ok(tap.formants[1] > first.formants[1]);
  assert.ok(powerAt(pcm, (glottal.start + glottal.end) / 2) < 1e-12);
  const contact = powerAt(pcm, (tap.start + tap.end) / 2);
  assert.ok(contact > 0 && contact < powerAt(pcm, 0.125));
});

test("oral and nasal vowels use the same pitch with different spectra", () => {
  const make = (ipa) => new Singer([[60, 0.05, ipa]], { lead: 0 });
  const oral = make("a");
  const nasal = make("ã");
  const dry = read(oral);
  const wet = read(nasal);
  assert.equal(nasal.phase, oral.phase);
  assert.equal(nasal.rng, oral.rng);
  assert.ok(nasal.port > 0 && oral.port === 0);
  assert.ok(wet.some((x, i) => Math.abs(x - dry[i]) > 0.01));
  assert.ok(vowel.ɜ[2] > vowel.ɝ[2]);
  assert.notDeepEqual(read(make("ɜː")), read(make("ɝ")));
});

test("nasal and lateral syllabic nuclei sustain without an inserted vowel", () => {
  const singer = new Singer(
    syllabics.map((ipa) => [57, 0.04, ipa]),
    { lead: 0 },
  );
  const pcm = read(singer);
  assert.equal(singer.score.phones.length, syllabics.length);
  for (const p of singer.score.phones) {
    assert.ok(p.syllabic && p.voice > 0);
    assert.ok(powerAt(pcm, (p.start + p.end) / 2) > 0);
  }
});
