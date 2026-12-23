import assert from "node:assert/strict";
import test from "node:test";
import { Singer, rate } from "../singer.mjs";

// The first control update sets the oscillator increment directly.
// Inspect the pitch before rendering any samples.
function pitchAt(line, time) {
  const singer = new Singer(line, { lead: 0, vibrato: 0 });
  singer.update(time);
  const midi = 69 + 12 * Math.log2((singer.inc * rate) / 440);
  return { midi, phone: singer.score.phones[singer.pi] };
}

const first = [48, 0.2, "ɑ"];
const rest = [null, 0.025, ""];
const second = [72, 0.2, "ma"];

test("a detached /m/ extending past the rest takes its own pitch from the start", () => {
  const line = [first, rest, second];
  const { midi, phone } = pitchAt(line, 0.16);
  assert.equal(phone.symbol, "m");
  assert.ok(phone.start < 0.16 && 0.16 < first[1]);
  assert.ok(phone.group.attack);
  // Allow the attack bend and oscillator drift.
  assert.ok(Math.abs(midi - 72) < 0.5, String(midi));
  assert.ok(Math.abs(pitchAt(line, 0.1).midi - 48) < 0.5);
});

test("connected pickups and tied vowels glide on the note grid", () => {
  const connected = pitchAt([first, second], 0.16);
  const held = pitchAt([first, [72, 0.2, "-"]], 0.16);
  assert.equal(connected.phone.symbol, "m");
  assert.equal(held.phone.symbol, "ɑ");
  // The 80 ms glide has started. A hold uses the wider 108 ms glide.
  assert.ok(Math.abs(connected.midi - 48.61) < 0.08);
  assert.ok(Math.abs(held.midi - 51.22) < 0.08);
});

test("a spoken onset after a pause follows its own pitch knots", () => {
  const line = [
    [48, 0.2, "ɑ", { pitch: [48, 48, 48], onset: 0, coda: 0, gain: 1 }],
    rest,
    [60, 0.2, "ma", { pitch: [58, 60, 61], onset: 0.07, coda: 0, gain: 1 }],
  ];
  const { midi, phone } = pitchAt(line, 0.25);
  assert.equal(phone.symbol, "m");
  assert.ok(Math.abs(midi - 58.3125) < 1e-8);
});
