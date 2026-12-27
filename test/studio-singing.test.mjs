import assert from "node:assert/strict";
import test from "node:test";
import { renderStudioSinging } from "voxel/studio-singing";
import { renderPack } from "../pack-render.mjs";
import { english } from "../packs.mjs";
import { parseScore, renderSinging } from "../singing.mjs";

test("studio preserves the sung clock, pickups, rests, and tie", async () => {
  const line = parseScore("@150 G3 stay R:.5 E4 oh F4 -");
  const options = {
    lead: 0,
    seed: 37,
    vibrato: 54,
    glide: 0.02,
    curves: {
      breath: [
        [0, 0.2],
        [2, 0.7],
      ],
    },
  };
  const pcm = renderStudioSinging(line, options);
  assert.equal(pcm.length, 33600);
  assert.ok(pcm.every((x) => Math.abs(x) <= 1));
  assert.ok(pcm.subarray(0, 9600).some(Boolean));
  assert.ok(pcm.subarray(10800, 13200).every((x) => x === 0));
  assert.ok(pcm.subarray(24000).some(Boolean));
  assert.deepEqual(pcm, await english.renderSinging(line, options, "studio"));
  const different = (y) => pcm.some((x, i) => Math.abs(x - y[i]) > 1e-4);
  assert.ok(different(renderSinging(line, options)));
  assert.ok(different(renderStudioSinging(line, { ...options, seed: 38 })));
  assert.ok(different(renderStudioSinging(line, { ...options, vibrato: 0 })));
});

test("studio sustains a pitched vowel across the register and handles a short release", () => {
  for (const note of [48, 62, 74, 84]) {
    const y = renderStudioSinging(
      [
        [note, 0.52, "i"],
        [note, 0.12, "ɪt"],
      ],
      { lead: 0, vibrato: 0 },
    );
    const period = Math.round(24000 / (440 * 2 ** ((note - 69) / 12)));
    let energy = 0,
      same = 0;
    for (let i = 3600; i < 9600; i++) {
      energy += y[i] ** 2;
      same += y[i] * y[i + period];
    }
    assert.ok(
      energy > 0.05 && same / energy > 0.45,
      [note, energy, same / energy].join(" "),
    );
    assert.ok(y.every((x) => Math.abs(x) <= 1));
  }
  const short = renderStudioSinging(
    [
      [36, 0.07, "n̩"],
      [84, 0.0407, "kæ"],
    ],
    { lead: 0.02 },
  );
  assert.equal(short.length, Math.round(0.1307 * 24000));
  assert.ok(short.some(Boolean) && short.every((x) => Math.abs(x) <= 1));
});

test("studio bounds its input and never substitutes another voice for a pack", async () => {
  const line = [[60, 0.25, "a"]];
  const spoken = [
    [60, 0.25, "a", { pitch: [60, 61, 60], gain: 1, onset: 0, coda: 0 }],
  ];
  assert.throws(() => renderStudioSinging(spoken), /singing score/);
  for (const voice of [
    null,
    3,
    [],
    { lead: -1 },
    { seed: 0.5 },
    { breath: 2 },
    { typo: 1 },
    { [Symbol()]: 1 },
  ])
    assert.throws(() => renderStudioSinging(line, voice));
  assert.throws(
    () => renderStudioSinging([...line, [null, 29.6, ""]]),
    /30 seconds/,
  );
  await assert.rejects(
    renderPack("singing", {}, line, {}, "studio"),
    /built-in/,
  );
});

test("studio breath follows the singer's active curve through a tied note", () => {
  const line = [
    [58, 0.21, "a"],
    [60, 0.22, "-"],
    [62, 0.18, "i"],
  ];
  const render = (breath, curve) =>
    renderStudioSinging(line, {
      lead: 0,
      breath,
      curves: curve && { breath: curve },
    });
  const dry = render(0);
  const flat = [
    [0, 0],
    [2, 0],
  ];
  const moving = [
    [0, 0],
    [0.5, 0.8],
    [1, 0.3],
    [2, 0],
  ];
  const same = (a, b) =>
    assert.equal(
      a.findIndex((x, i) => x !== b[i]),
      -1,
    );
  same(dry, render(1, flat));
  const shaped = render(0, moving);
  same(shaped, render(1, moving));
  assert.ok(
    shaped
      .subarray(5300, 8400)
      .some((v, i) => Math.abs(v - dry[5300 + i]) > 0.01),
  );
  same(
    renderStudioSinging(line),
    renderStudioSinging(line, { breath: 0.24, seed: 1 }),
  );
});
