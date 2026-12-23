import assert from "node:assert/strict";
import test from "node:test";
import { render, Singer } from "../singer.mjs";

const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, a + " vs " + b);
const line = [[60, 0.1, "i"]];

test("curves follow the consonant onset, tied vowel, rest, and coda after edits", () => {
  for (const duration of [0.08, 0.32]) {
    const singer = new Singer(
      [
        [60, duration, "ti"],
        [62, 0.12, "-"],
        [null, 0.2, ""],
        [65, 0.24, "ɑm"],
      ],
      {
        curves: {
          breath: [
            [0, 0],
            [0.5, 1],
            [1, 0.2],
            [2, 0.6],
          ],
        },
      },
    );
    const [first, hold, last] = singer.score.notes.map((note) => note.group);
    assert.equal(first, hold);
    assert.ok(first.begin < first.start);
    const at = (t, value) => {
      singer.update(t);
      close(singer.current.breath, value);
    };
    at(0, 0);
    at(first.begin, 0);
    at(first.begin + (first.finish - first.begin) / 4, 0.5);
    at((first.begin + first.finish) / 2, 1);
    at(first.finish, 0.2);
    at(first.finish + 0.1, 0.2);
    at(last.begin, 0.2);
    at((last.begin + last.finish) / 2, 0.4);
    at(last.finish, 0.6);
  }
});

test("spoken automation clamps before and after the specified knots", () => {
  const spoken = [
    60,
    0.12,
    "sit",
    {
      onset: 0.03,
      coda: 0.03,
      pitch: [60, 61, 59],
      gain: 1,
    },
  ];
  const singer = new Singer([spoken], {
    lead: 0,
    effort: 1,
    curves: {
      effort: [
        [0.25, 0.8],
        [0.75, 0.2],
      ],
    },
  });
  close(singer.current.effort, 0.8);
  singer.update(0.06);
  close(singer.current.effort, 0.5);
  singer.update(0.11);
  close(singer.current.effort, 0.2);
});

test("a live edit takes over one parameter with smoothing at the next hop", () => {
  const curves = {
    breath: [
      [0, 0],
      [1, 1],
    ],
    effort: [
      [0, 1],
      [1, 0],
    ],
  };
  const singer = new Singer(line, { lead: 0, curves });
  curves.breath[1][1] = 0;
  assert.throws(() => singer.set({ breath: 0.1, effort: NaN }));
  assert.throws(() => singer.set({ curves }));
  singer.read(new Float32Array(61));
  close(singer.current.breath, 0.025);
  singer.set({ breath: 0.8 });
  singer.read(new Float32Array(59));
  close(singer.current.breath, 0.025);
  singer.read(new Float32Array(1));
  close(singer.current.breath, 0.025 + 0.09 * (0.8 - 0.025));
  close(singer.current.effort, 0.95);
});

test("invalid automation fails at construction", () => {
  const bad = [
    null,
    [],
    {},
    1,
    { glide: [[0, 0.1]] },
    { scale: [[0, 0.79]] },
    { scale: [[0, 1.17]] },
    { roughness: [[0, 1.1]] },
    { breath: [], effort: [[0, 0]] },
    { effort: null },
    { effort: Array(10001) },
    { breath: Array(1) },
  ];
  for (const points of [
    [[0]],
    [[0, 0, 0]],
    [[-1, 0]],
    [[1.1, 0]],
    [
      [0, 1],
      [0, 0],
    ],
    [
      [1, 1],
      [0.9, 0],
    ],
    [[NaN, 0]],
    [[0, Infinity]],
    [[0, -0.1]],
    [[0, 1.1]],
    [["0", 0]],
    [[0, "0"]],
  ])
    bad.push({ effort: points });
  for (const curves of bad) assert.throws(() => new Singer(line, { curves }));
});

test("curved playback is block independent and constant curves match static controls", () => {
  const options = { lead: 0, seed: 17 };
  const original = render(line, options);
  const fixed = { breath: [[0, 0.24]], effort: [[0, 0.56]] };
  assert.deepEqual(render(line, { ...options, curves: fixed }), original);
  const curves = {
    breath: [
      [0, 0.24],
      [1, 0.6],
    ],
    effort: [
      [0, 1],
      [1, 0],
    ],
  };
  const singer = new Singer(line, { ...options, curves });
  const out = new Float32Array(singer.frames);
  for (let i = 0; i < out.length; i += 127)
    singer.read(out.subarray(i, i + 127));
  assert.deepEqual(out, render(line, { ...options, curves }));
  assert.ok(out.every(Number.isFinite));
  assert.ok(out.some((v, i) => v !== original[i]));
});
