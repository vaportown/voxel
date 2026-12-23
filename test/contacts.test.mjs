import assert from "node:assert/strict";
import test from "node:test";
import { contactDimensions, contactFeatures } from "../contacts.mjs";
import { plan } from "../plan.mjs";

const note = (ipa) => [60, 0.35, ipa];
const phones = (ipa) => plan([note(ipa)]).phones;
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, a + " vs " + b);

test("the two sides integrate actual closure and release lengths", () => {
  for (const ipa of ["pi", "bi"]) {
    const sequence = phones(ipa);
    const [closure, release] = sequence;
    const at = contactFeatures(sequence);
    const voiced = Number(ipa === "bi");
    close(at(release.start - 0.0075)[52], 0.5);
    const x = at(release.start);
    close(x[1 + voiced], 1 - Math.exp((closure.start - closure.end) / 0.005));
    close(x[13 + voiced], 1 - Math.exp((release.start - release.end) / 0.005));
    close(x[53], 1);
    close(x[56], 1 - voiced);
    close(at(release.start + 0.0175)[54], 0.5);
  }
});

test("a release between frame centres contributes on both sides", () => {
  const at = contactFeatures([
    { symbol: "k", start: 0, end: 0.003, linked: true },
    { symbol: "k", start: 0.003, end: 0.005, burst: true, linked: true },
    { symbol: "i", start: 0.005, end: 0.1, linked: false },
  ]);
  const mass = 1 - Math.exp(-0.002 / 0.005);
  close(at(0)[13], mass * Math.exp(-0.003 / 0.005));
  close(at(0.01)[3], mass * Math.exp(-0.005 / 0.005));
});

test("place, manner and voicing fade on both vowel edges over 60 ms", () => {
  const sequence = phones("biθ");
  const at = contactFeatures(sequence);
  const vowel = sequence[2];
  const x = at(vowel.start + 0.03);
  for (const k of [20, 26, 33]) close(x[k], 0.5);
  close(at(vowel.start + 0.061)[20], 0);
  const y = at(vowel.end - 0.015);
  for (const k of [38, 44]) close(y[k], 0.75);
  close(y[49], -0.75);
  const next = (ipa) => contactFeatures(phones(ipa))(0.19);
  assert.ok(next("ki")[51] > 2 * next("ku")[51]);
});

test("clusters, damped releases and final stops have distinct cues", () => {
  const across = plan([note("in"), note("ti")]).phones;
  const x = contactFeatures(across)(across[2].start);
  for (const k of [58, 59, 60]) close(x[k], 1);
  const ch = phones("tʃi");
  const at = contactFeatures(ch);
  close(at(ch[1].start)[57], 1);
  close(at(ch[2].start)[61], 1);
  for (const ipa of ["it", "id"]) {
    const sequence = phones(ipa);
    const end = sequence.at(-1);
    const last = contactFeatures(sequence);
    close(last(end.start)[55], 1);
    close(last(end.end - 0.006)[ipa === "it" ? 62 : 63], 0.9);
  }
});

test("a scored rest blocks both directions even when a pickup fills it", () => {
  const sequence = plan([note("it"), [null, 0.01, ""], note("ʃu")]).phones;
  const at = contactFeatures(sequence);
  const end = sequence[2].end;
  close(sequence[3].start, end);
  assert.equal(sequence[2].linked, false);
  const before = at(end - 0.001);
  close(before[15], 0);
  close(before[37], 0);
  const after = at(sequence[3].start + 0.001);
  for (const k of [3, 20, 54, 60, 61]) close(after[k], 0);
  assert.ok(after instanceof Float32Array);
  assert.equal(after.length, contactDimensions);
  assert.ok(after.every(Number.isFinite));
  assert.deepEqual(at(3), new Float32Array(contactDimensions));
});
