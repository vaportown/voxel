import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate as turn } from "node:timers/promises";
import { timeline, plan } from "voxel/plan";
import { createVoxel } from "voxel/worklet";
import { speech } from "voxel/speech";
import { fromAlbum, parseScore } from "voxel/singing";
import { fromAlbum as lightweight } from "voxel/album";
import { resample } from "../native-rate.mjs";

const short = [[64, 0.213, "pi"]];
const options = { lead: 0, sampleRate: 44100 };

test("phonemes track the dry clock through stops, diphthongs, and silence", () => {
  assert.equal(lightweight, fromAlbum);
  for (const line of [
    speech("Take me, please.").line,
    parseScore("@107 C4 night D4 - R C4 sing"),
  ]) {
    const score = plan(line, 0.137);
    const times = timeline(line, { lead: 0.137, sampleRate: 44100 });
    assert.equal(
      times.frames,
      Math.round((Math.round(score.seconds * 24000) * 44100) / 24000),
    );
    assert.equal(times.phoneAt(-0.1), null);
    assert.equal(times.phoneAt(NaN), null);
    assert.equal(times.phoneAt(times.duration), null);
    assert.ok(times.phones.some((p) => p.burst));
    assert.ok(
      times.phones.some(
        (p, i) => i && p.start - times.phones[i - 1].end > 0.05,
      ),
    );
    for (const [i, p] of times.phones.entries()) {
      assert.deepEqual(times.sounds[i], [p.start, p.end, p.ipa]);
      assert.equal(p.startFrame, Math.round(score.phones[i].start * 44100));
      assert.equal(times.phoneAt(p.start), p);
      assert.notEqual(times.phoneAt(p.end), p);
      if (i && p.startFrame > times.phones[i - 1].endFrame)
        assert.equal(times.phoneAt((p.startFrame - 1) / 44100), null);
    }
  }
});

test("device conversion preserves pitch, rejects aliases and adds no delay", () => {
  const tone = (hz) =>
    Float32Array.from(
      { length: 2400 },
      (_, i) => 0.5 * Math.sin((i * 2 * Math.PI * hz) / 24000),
    );
  const pcm = tone(440);
  assert.equal(resample(pcm, 24000), pcm);
  for (const sampleRate of [8000, 44100, 48000, 96000]) {
    const out = resample(pcm, sampleRate);
    assert.equal(out.length, sampleRate / 10);
    for (let i = 80; i < out.length - 80; i++)
      assert.ok(
        Math.abs(
          out[i] - 0.5 * Math.sin((i * 2 * Math.PI * 440) / sampleRate),
        ) < 0.0005,
      );
    const click = new Float32Array(2400);
    click[1200] = 1;
    const impulse = resample(click, sampleRate);
    assert.equal(impulse.indexOf(Math.max(...impulse)), sampleRate / 20);
  }
  assert.ok(
    resample(tone(7000), 8000)
      .subarray(20, -20)
      .every((x) => Math.abs(x) < 0.001),
  );
  for (const sampleRate of [-1, NaN, Infinity, 384000]) {
    assert.throws(() => resample(pcm, sampleRate), RangeError);
    assert.throws(() => timeline(short, { sampleRate }), RangeError);
  }
});

test("48 kHz matches every other sample of the general 96 kHz converter", () => {
  // Both conversions use the full bandwidth. The 96 kHz clock also
  // visits each integer and half-sample phase in the same tap order.
  for (const length of [0, 1, 2, 15, 16, 17, 31, 32, 33, 257, 4097]) {
    const pcm = Float32Array.from({ length }, (_, i) => 1.25 * Math.sin(i * i));
    if (length) pcm[0] = -1.5;
    if (length > 1) pcm[length - 1] = 1.5;
    const reference = resample(pcm, 96000).filter((_, i) => i % 2 === 0);
    const paired = resample(pcm, 48000);
    assert.equal(paired.length, length * 2);
    assert.deepEqual(new Uint32Array(paired.buffer), new Uint32Array(reference.buffer));
  }
});

function scene(t) {
  const workers = [],
    modules = [];
  const context = {
    sampleRate: 44100,
    currentTime: 1,
    audioWorklet: {
      async addModule(url) {
        modules.push(url);
      },
    },
  };
  globalThis.Worker = class {
    constructor(url, options) {
      assert.equal(options.type, "module");
      this.url = url;
      workers.push(this);
    }
    postMessage(data) {
      this.request = data;
    }
    terminate() {
      this.terminated = true;
    }
    complete() {
      const { line, voice, sampleRate } = this.request;
      const { frames } = timeline(line, { lead: voice.lead, sampleRate });
      this.onmessage({ data: { pcm: new Float32Array(frames) } });
    }
  };
  globalThis.AudioWorkletNode = class {
    events = [];
    constructor(ctx, name, options) {
      assert.equal(ctx, context);
      assert.equal(name, "voxel-mono");
      assert.equal(options.numberOfInputs, 0);
      assert.deepEqual(options.outputChannelCount, [1]);
    }
    port = {
      close() {
        this.closed = true;
      },
    };
    parameters = new Map([
      [
        "gate",
        {
          cancelScheduledValues: (t) => this.events.push(["cancel", t]),
          setValueAtTime: (v, t) => this.events.push([v, t]),
        },
      ],
    ]);
    disconnect() {
      this.disconnected = true;
    }
  };
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.AudioWorkletNode;
  });
  return { workers, modules, context };
}

test("one module per context, bounded parallel rendering, deterministic starts and stops", async (t) => {
  const { workers, modules, context } = scene(t);
  const engine = createVoxel(context);
  const jobs = [0, 1, 2, 3].map((seed) =>
    engine.prepare(short, { voice: { seed, lead: 0 } }),
  );
  await turn();
  assert.equal(workers.length, 2);
  assert.equal(modules.length, 1);
  assert.match(modules[0].pathname, /processor.mjs$/);
  for (let i = 0; i < 4; i++) {
    const w = workers[i % 2];
    assert.deepEqual(w.request.voice, { seed: i, lead: 0 });
    w.complete();
  }
  const takes = await Promise.all(jobs);
  for (const take of takes) {
    assert.equal(take.startTime, null);
    assert.equal(take.phoneAt(), null);
    assert.throws(() => take.start(-1), RangeError);
    take.start(1.100003);
    assert.equal(take.startTime, 1.1);
    assert.throws(() => take.start());
    const p = take.phones.at(-1);
    assert.equal(take.phoneAt(take.startTime + p.start), p);
    take.stop(1.25);
    assert.equal(take.phoneAt(1.25), null);
    assert.deepEqual(take.node.events, [
      [1, 1.1],
      ["cancel", 1.25],
      [-1, 1.25],
    ]);
    take.node.port.onmessage({ data: "ended" });
    await take.ended;
    assert.ok(take.node.port.closed && take.node.disconnected);
  }
  engine.close();
  assert.ok(workers.every((w) => w.terminated));
  await assert.rejects(engine.prepare(short), { name: "AbortError" });
});

test("cancelling queued and running jobs leaves other voices intact", async (t) => {
  const { workers, context } = scene(t);
  const engine = createVoxel(context, { workers: 1, workerURL: "worker.js" });
  const first = new AbortController(),
    second = new AbortController();
  const job = engine.prepare(short, { signal: first.signal });
  const next = engine.prepare(short, { signal: second.signal });
  const line = structuredClone(short);
  const third = engine.prepare(line, { lead: 0 });
  line[0][1] = 0.9;
  await turn();
  second.abort();
  await assert.rejects(next, { name: "AbortError" });
  assert.equal(workers.length, 1);
  first.abort();
  await assert.rejects(job, { name: "AbortError" });
  assert.ok(workers[0].terminated);
  assert.equal(workers[1].url, "worker.js");
  assert.deepEqual(workers[1].request.line, short);
  workers[1].complete();
  const take = await third;
  assert.equal(take.frames, timeline(short, options).frames);
  const pending = [engine.prepare(short), engine.prepare(short)];
  await turn();
  engine.close();
  engine.close();
  await take.ended;
  for (const job of pending) await assert.rejects(job, { name: "AbortError" });
  assert.ok(workers.every((w) => w.terminated));
  assert.throws(() => take.start());
});

test("cancelling a batch starts only the next surviving take", async (t) => {
  const { workers, context } = scene(t);
  const engine = createVoxel(context, { workers: 1 });
  t.after(() => engine.close());
  const controllers = Array.from({ length: 8 }, () => new AbortController());
  const cancelled = controllers.map(({ signal }) =>
    assert.rejects(engine.prepare(short, { signal }), { name: "AbortError" }),
  );
  const next = engine.prepare(short, { voice: { seed: 42 } });
  await turn();
  for (const controller of controllers) controller.abort();
  await Promise.all(cancelled);
  workers.at(-1).complete();
  (await next).stop();
  assert.equal(workers.length, 2);
  assert.ok(workers[0].terminated);
  assert.equal(workers[1].request.voice.seed, 42);
});

test("a failed module leaves the next take to a fresh worker", async (t) => {
  const { workers, context } = scene(t);
  const engine = createVoxel(context, { workers: 1 });
  const jobs = [1, 2, 3].map((seed) =>
    engine.prepare(short, { voice: { seed } }),
  );
  t.after(() => {
    engine.close();
    return Promise.allSettled(jobs);
  });
  await turn();
  const late = workers[0].onmessage;
  late({ data: { error: "Module failed", restart: true } });
  await assert.rejects(jobs[0], /Module failed/);
  assert.ok(workers[0].terminated);
  assert.equal(workers[1].request.voice.seed, 2);
  late({ data: { error: "Late reply" } });
  workers[1].onmessage({ data: { error: "Invalid preset" } });
  await assert.rejects(jobs[1], /Invalid preset/);
  assert.equal(workers.length, 2);
  assert.equal(workers[1].request.voice.seed, 3);
  workers[1].complete();
  (await jobs[2]).stop();
});

test("failed registration can retry and close interrupts a stalled module", async (t) => {
  const { context, workers } = scene(t);
  assert.throws(() => createVoxel({}));
  assert.throws(() => createVoxel(context, { workers: 5 }));
  const engine = createVoxel(context);
  context.audioWorklet.addModule = async () => {
    throw Error("unavailable");
  };
  await assert.rejects(engine.prepare(short), /unavailable/);
  context.audioWorklet.addModule = async () => {};
  const job = engine.prepare(short);
  await turn();
  workers[0].onerror({ message: "network error" });
  await assert.rejects(job, /network error/);
  assert.ok(workers[0].terminated);
  const stalled = createVoxel({
    ...context,
    audioWorklet: { addModule: () => new Promise(() => {}) },
  });
  const loading = stalled.prepare(short);
  stalled.close();
  await assert.rejects(loading, { name: "AbortError" });
  engine.close();
});

test("a scene recovers after the browser remembers a failed processor", async (t) => {
  const { context, workers } = scene(t);
  // A worklet keeps the first response for each address, even a failed one.
  const responses = new Map();
  let online = false;
  context.audioWorklet.addModule = async (url) => {
    const { href } = new URL(url, "https://game.test/");
    if (!responses.has(href)) responses.set(href, online);
    if (!responses.get(href)) throw new DOMException("Not loaded", "AbortError");
  };
  const processorURL = "/voice/processor.mjs?signature=a%2Fb";
  const engine = createVoxel(context, { workers: 1, processorURL });
  const other = createVoxel(context, { workers: 1, processorURL });
  t.after(() => {
    engine.close();
    other.close();
  });
  for (const attempts of [1, 2]) {
    const together = [engine.prepare(short), other.prepare(short)];
    for (const { status } of await Promise.allSettled(together))
      assert.equal(status, "rejected");
    assert.equal(responses.size, attempts);
  }
  // A scene made later shares the context, so it must not repeat an old address.
  const late = createVoxel(context, { workers: 1, processorURL });
  t.after(() => late.close());
  await assert.rejects(late.prepare(short), { name: "AbortError" });
  assert.equal(responses.size, 3);
  online = true;
  for (const [i, voxel] of [engine, other, late].entries()) {
    const job = voxel.prepare(short);
    await turn();
    workers[i]?.complete();
    (await job).stop();
  }
  assert.equal(responses.size, 4);
  for (const href of responses.keys()) {
    const { pathname, search } = new URL(href);
    assert.equal(pathname + search, processorURL);
  }
});

test("the mono processor starts and cuts inside a block without leaking a tail", async (t) => {
  let Processor;
  globalThis.AudioWorkletProcessor = class {
    port = {
      events: [],
      postMessage(value) {
        this.events.push(value);
      },
    };
  };
  globalThis.registerProcessor = (name, ctor) => {
    assert.equal(name, "voxel-mono");
    Processor = ctor;
  };
  t.after(() => {
    delete globalThis.AudioWorkletProcessor;
    delete globalThis.registerProcessor;
  });
  await import("voxel/processor");
  const processor = new Processor({
    processorOptions: { pcm: Float32Array.of(1, 2, 3, 4, 5) },
  });
  function block(...gate) {
    const pcm = new Float32Array(4);
    return [processor.process([], [[pcm]], { gate }), ...pcm];
  }
  assert.deepEqual(block(0), [true, 0, 0, 0, 0]);
  assert.deepEqual(block(0, 0, 1, 1), [true, 0, 0, 1, 2]);
  assert.deepEqual(block(1, -1, -1, -1), [false, 3, 0, 0, 0]);
  assert.deepEqual(block(1), [false, 0, 0, 0, 0]);
  assert.deepEqual(processor.port.events, ["ended"]);
});
