import test from "node:test";
import assert from "node:assert/strict";
import { codaMix } from "../quality.mjs";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { rate } from "../singer.mjs";

test("the fit leaves onsets, /mp/, other places, and zero blends alone", () => {
  const weights = { final: [1, 1], linked: [1, 1] };
  for (const word of ["pɑ", "ɑt", "ɑk", "ɑmp", "ɑb", "pɛ"]) {
    const { phones } = plan(speech("/" + word + "/.").line);
    assert.equal(codaMix(phones, weights), undefined);
  }
  const { phones } = plan(speech("Please stop.").line);
  assert.equal(codaMix(phones, { final: [0, 0], linked: [0, 0] }), undefined);
});

test("blend starts and ends in the learned signal, with separate closure and release weights", () => {
  const { phones } = plan(speech("Stop the soup.").line);
  const weights = { final: [0.5, 1], linked: [1, 0] };
  const blend = codaMix(phones, weights);
  const releases = phones.filter((p) => p.burst && p.symbol === "p");
  assert.equal(releases.length, 2);
  for (const [index, p] of releases.entries()) {
    const before = phones[phones.indexOf(p) - 1];
    const [closure, burst] = weights[index ? "final" : "linked"];
    assert.equal(blend(Math.floor(before.start * rate)), 1);
    assert.equal(blend(((before.start + before.end) * rate) / 2), 1 - closure);
    assert.equal(blend(p.start * rate), 1 - burst);
    assert.equal(blend(Math.ceil(p.end * rate)), 1);
  }
  const sample = codaMix(phones, weights);
  let last = 1;
  for (let i = 0; i < 2 * rate; i++) {
    const a = sample(i);
    assert.ok(a >= 0 && a <= 1 && Math.abs(a - last) < 0.04);
    last = a;
  }
});

test("the candidate renderer reproduces Source with the original profile", async () => {
  const { renderVoice, renderWithProfile } = await import("../voice.mjs");
  const { default: model } = await import("../contacts-profile.mjs");
  const { line } = speech("Stop.");
  assert.deepEqual(
    renderWithProfile(line, {}, model, "projection"),
    renderVoice(line, {}, "source"),
  );
  assert.throws(() => renderWithProfile(line, {}, model, "unknown"));
});
