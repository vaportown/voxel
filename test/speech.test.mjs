import test from "node:test";
import assert from "node:assert/strict";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { Singer, render, rate } from "../singer.mjs";
import { parseDictionary } from "../english.mjs";

const utterance = "Are you coming home?";
const compile = (s, opts) => plan(speech(s, opts).line);
test("questions lift the last boundary, statements and wh-questions fall", () => {
  const question = compile(utterance),
    statement = compile("Are you coming home.");
  const last = (p) => p.notes.at(-1).speech.pitch;
  assert.ok(last(question)[2] > last(question)[1]);
  assert.ok(last(statement)[2] < last(statement)[1]);
  assert.ok(last(compile("Where are you going?"))[2] < last(question)[2]);
  assert.equal(statement.seconds, question.seconds);
  for (const [i, n] of question.notes.entries()) {
    if (i > 0)
      assert.equal(n.speech.pitch[0], question.notes[i - 1].speech.pitch[2]);
  }
});
test("base pitch, expression, and speed are independent controls", () => {
  const flat = compile(utterance, { expression: 0, pitch: 220 });
  for (const note of flat.notes)
    assert.deepEqual(note.speech.pitch, [57, 57, 57]);
  const fast = compile(utterance, { speed: 1.5, pitch: 220, expression: 0 });
  assert.ok(Math.abs(fast.seconds - 0.2 - (flat.seconds - 0.2) / 1.5) < 1e-10);
  for (const opts of [
    { speed: 0 },
    { pitch: NaN },
    { expression: 2 },
    { dictionary: "x" },
  ])
    assert.throws(() => speech(utterance, opts));
  assert.throws(() => speech("a ".repeat(5001)));
});
test("all syllables retain their onsets and codas within their own intervals", () => {
  for (const speed of [0.65, 1.6]) {
    const { notes, phones } = compile(
      "Hello, world! This is Voxel. Can you hear me?",
      { speed },
    );
    let t = 0;
    for (const p of phones) {
      assert.ok(p.end > p.start && p.start >= t - 1e-9);
      t = p.end;
    }
    for (const n of notes) {
      const section = phones.filter((p) => p.group === n.group);
      assert.ok(Math.abs(section[0].start - n.start) < 1e-9);
      assert.ok(Math.abs(section.at(-1).end - n.end) < 1e-9);
    }
  }
  const { line } = speech("Home.");
  for (const gesture of [
    null,
    { ...line[0][3], onset: 8 },
    { ...line[0][3], pitch: [55, NaN, 57] },
  ])
    assert.throws(() => plan([[...line[0].slice(0, 3), gesture]]));
  assert.throws(() => plan([...line, [62, 0.2, "-"]]));
});
test("a local dictionary resolves guesses and IPA bypasses spelling", () => {
  assert.deepEqual(speech("Snail, snail.").guesses, ["snail"]);
  const dictionary = parseDictionary("snail S N EY1 L");
  assert.deepEqual(speech("Snail.", { dictionary }).guesses, []);
  assert.equal(speech("/sneɪl/").line[0][2], "sneɪl");
});
test("spoken PCM respects punctuation silence and ignores singing vibrato", () => {
  const { line } = speech("Hello, world.");
  const pcm = render(line, { detail: 0.7 });
  assert.ok(pcm.every(Number.isFinite));
  assert.ok(pcm.some((x) => Math.abs(x) > 0.04));
  const t = plan(line).notes[1].end;
  assert.ok(
    pcm
      .slice((t + 0.04) * rate, (t + 0.12) * rate)
      .every((x) => Math.abs(x) < 1e-5),
  );
  assert.deepEqual(
    pcm,
    render(line, { detail: 0.7, vibrato: 0, pace: 3, glide: 0.2 }),
  );
  const singer = new Singer(line, { detail: 0.7 });
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < out.length; i += 127)
    singer.read(out.subarray(i, i + 127));
  assert.deepEqual(out, pcm);
});

test("the sung profile matches its training renderer and stays out of speech", async () => {
  const { default: envelope } = await import("../singing-profile.mjs");
  const melody = [
    [60, 0.3, "ɑ"],
    [62, 0.3, "-"],
  ];
  const sung = render(melody, { resonance: 1 });
  assert.ok(sung.every(Number.isFinite));
  const dry = render(melody);
  assert.ok(sung.some((x, i) => Math.abs(x - dry[i]) > 0.01));
  assert.deepEqual(dry, render(melody, { resonance: 0 }));
  const reference = render(melody, { envelope, detail: 1 });
  assert.ok(sung.every((x, i) => Math.abs(x - reference[i]) < 1e-6));
  const { line } = speech("Voice.");
  assert.deepEqual(render(line), render(line, { resonance: 1, detail: 1 }));
  assert.throws(() => render(melody, { resonance: 2 }));
});

test("the speech CLI reports guesses, rejects invalid speed, and protects a take", async (t) => {
  const { spawnSync } = await import("node:child_process");
  const { mkdtempSync, readFileSync, rmSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const { fileURLToPath } = await import("node:url");
  const dir = mkdtempSync(join(tmpdir(), "voxel-speech-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const out = join(dir, "voice.wav");
  const cli = fileURLToPath(new URL("../speak.mjs", import.meta.url));
  const run = (...args) =>
    spawnSync(process.execPath, [cli, ...args, "--out", out], {
      encoding: "utf8",
    });
  const invalid = run("Hello", "--speed", "0");
  assert.equal(invalid.status, 1);
  assert.match(invalid.stderr, /Speed/);
  const example = run("Snail.");
  assert.equal(example.status, 0, example.stderr);
  assert.match(example.stderr, /snail/);
  const audio = readFileSync(out);
  const { wav } = await import("../wav.mjs");
  const { renderVoice } = await import("../voice.mjs");
  const { line } = speech("Snail.");
  assert.deepEqual(audio, Buffer.from(wav(renderVoice(line))));
  const dry = join(dir, "dry.wav");
  const bypass = spawnSync(process.execPath, [
    cli, "Snail.", "--no-contour", "--out", dry,
  ]);
  assert.equal(bypass.status, 0);
  assert.deepEqual(readFileSync(dry), Buffer.from(wav(render(line))));
  assert.equal(audio.toString("ascii", 0, 4), "RIFF");
  assert.equal(audio.readUInt32LE(24), rate);
  assert.equal(run("Hi").status, 1);
  assert.deepEqual(readFileSync(out), audio);
});
