import test from "node:test";
import assert from "node:assert/strict";
import {
  frames,
  contextDimensions,
  transitionDimensions,
} from "../contour.mjs";
import { speech } from "../speech.mjs";
import profile from "../contacts-profile.mjs";
import { createVoice, renderVoice, renderWithProfile } from "../voice.mjs";

test("the transition features extend the Classic representation without changing its inputs", () => {
  const { line } = speech("The puppy took my toast. Please pass the soup.");
  assert.deepEqual(
    speech("The puppy took my toast. Please pass the soup.").guesses,
    [],
  );
  let active = 0;
  const base = [...frames(line, 520, 0.2, undefined, 2)];
  for (const [i, x] of [
    ...frames(line, base.length, 0.2, undefined, 4),
  ].entries()) {
    if (!x) {
      assert.equal(base[i], null);
      continue;
    }
    assert.equal(x.length, transitionDimensions);
    assert.deepEqual(x.subarray(0, contextDimensions), base[i]);
    if (x.subarray(contextDimensions).some(Boolean)) active++;
  }
  assert.ok(active > 80);
});

test("Contacts playback uses the benchmark profile on the same sample grid in any block size", () => {
  const { line } = speech("/stɑp/ /bɪtʃ/. /ʔn̩/ /ɾɑ̃/.");
  assert.equal(profile.version, 4);
  const pcm = renderVoice(line, {}, "contacts");
  const base = renderVoice(line);
  assert.equal(pcm.length, base.length);
  assert.ok(pcm.some((x, i) => Math.abs(x - base[i]) > 0.001));
  assert.ok(pcm.every((x) => Number.isFinite(x) && Math.abs(x) <= 1));
  assert.deepEqual(pcm, renderWithProfile(line, {}, profile));
  const stream = createVoice(line, {}, "contacts");
  const out = new Float32Array(stream.frames);
  for (let i = 0; i < out.length; i += 197)
    stream.read(out.subarray(i, i + 197));
  assert.deepEqual(out, pcm);
  assert.throws(
    () => createVoice([[60, 0.23, "bi"]], {}, "contacts"),
    /speech/,
  );
});
