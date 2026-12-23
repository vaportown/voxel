import { timeline } from "./plan.mjs";

const registrations = new WeakMap();
const cancelled = () =>
  new DOMException("Voxel preparation cancelled.", "AbortError");

function register(context, url) {
  let registration = registrations.get(context);
  if (!registration) {
    registration = context.audioWorklet.addModule(url).catch((error) => {
      registrations.delete(context);
      throw error;
    });
    registrations.set(context, registration);
  }
  return registration;
}

// One job at a time in each module worker. Cancelling an in-flight synchronous
// render requires terminating that worker. Other voices can keep rendering.
function pool(limit, url) {
  const idle = [],
    queue = [];
  const active = new Set();
  function create() {
    if (url) return new Worker(url, { type: "module" });
    return new Worker(new URL("./render-worker.mjs", import.meta.url), {
      type: "module",
    });
  }

  let pumping = false;
  function pump() {
    if (pumping) return;
    pumping = true;
    while (active.size < limit && queue.length) {
      if (queue[0].signal.aborted) break;
      const job = queue.shift();
      active.add(job);
      try {
        const worker = (job.worker = idle.pop() ?? create());

        worker.onmessage = ({ data }) => {
          if (data.error) finish(job, new Error(data.error));
          else finish(job, null, data.pcm);
        };
        worker.onerror = (event) =>
          finish(
            job,
            new Error(event.message || "Voxel worker failed."),
            null,
            true,
          );
        worker.onmessageerror = () =>
          finish(job, new Error("Cannot decode Voxel audio."), null, true);
        worker.postMessage(job.data);
      } catch (error) {
        finish(job, error, null, true);
      }
    }
    pumping = false;
  }

  function finish(job, error, pcm, terminate = false) {
    if (!active.delete(job)) {
      const index = queue.indexOf(job);
      if (index < 0) return;
      queue.splice(index, 1);
    }
    job.signal?.removeEventListener("abort", job.abort);
    if (job.worker) {
      job.worker.onmessage =
        job.worker.onerror =
        job.worker.onmessageerror =
          null;
      if (terminate) job.worker.terminate();
      else idle.push(job.worker);
    }
    if (error) job.reject(error);
    else job.resolve(pcm);
    pump();
  }

  return {
    run(data, signal) {
      return new Promise((resolve, reject) => {
        const job = { data, signal, resolve, reject };
        job.abort = () => finish(job, cancelled(), null, true);
        signal?.addEventListener("abort", job.abort, { once: true });
        queue.push(job);
        pump();
      });
    },
    close() {
      for (const worker of idle.splice(0)) worker.terminate();
    },
  };
}

function playback(context, timing, pcm, takes) {
  if (!(pcm instanceof Float32Array) || pcm.length !== timing.frames)
    throw Error("Audio length differs from the phoneme timeline.");
  const node = new AudioWorkletNode(context, "voxel-mono", {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    processorOptions: { pcm },
  });
  const gate = node.parameters.get("gate");
  const rate = timing.sampleRate;
  let start = null,
    stop = Infinity,
    ended = false,
    complete;
  const done = new Promise((resolve) => {
    complete = resolve;
  });
  function finish() {
    if (ended) return;
    ended = true;
    node.disconnect();
    node.port.onmessage = null;
    node.port.close();
    node.onprocessorerror = null;
    takes.delete(take);
    complete();
  }
  node.port.onmessage = finish;
  node.onprocessorerror = finish;
  function at(when) {
    if (!Number.isFinite(when) || when < 0)
      throw RangeError("Use a nonnegative context time.");
    return Math.round(Math.max(context.currentTime, when) * rate);
  }
  const take = {
    ...timing,
    node,
    ended: done,
    get startTime() {
      return start === null ? null : start / rate;
    },
    start(when = context.currentTime) {
      if (ended || start !== null)
        throw Error("Prepare a new take to play again.");
      start = at(when);
      gate.setValueAtTime(1, start / rate);
    },
    stop(when = context.currentTime) {
      if (ended) return;
      const frame = at(start === null ? context.currentTime : when);
      if (frame >= stop) {
        if (when <= context.currentTime) finish();
        return;
      }
      stop = frame;
      gate.cancelScheduledValues(stop / rate);
      gate.setValueAtTime(-1, stop / rate);
      if (start === null || when <= context.currentTime) finish();
    },
    phoneAt(when = context.currentTime) {
      if (
        start === null ||
        !Number.isFinite(when) ||
        when < start / rate ||
        when >= stop / rate
      )
        return null;
      const frame = Math.floor(when * rate + 1e-6) - start;
      return timing.phoneAt(frame / rate);
    },
  };
  takes.add(take);
  return take;
}

// Use one engine for the scene. The caller owns the context, the spatial
// graph, and the common start time for a group of prepared takes.
export function createVoxel(
  context,
  { workers = 2, processorURL, workerURL } = {},
) {
  if (!context?.audioWorklet)
    throw Error("Voxel requires AudioWorklet in a secure context.");
  if (!Number.isInteger(workers) || workers < 1 || workers > 4)
    throw RangeError("Use one to four Voxel workers.");
  const renderer = pool(workers, workerURL);
  const takes = new Set();
  const lifetime = new AbortController();

  return {
    async prepare(
      line,
      { preset, voice = {}, lead = voice.lead ?? 0.2, signal } = {},
    ) {
      const alive = signal
        ? AbortSignal.any([lifetime.signal, signal])
        : lifetime.signal;
      if (alive.aborted) throw cancelled();
      const sampleRate = context.sampleRate;
      const timing = timeline(line, { lead, sampleRate });
      const data = structuredClone({
        line,
        voice: { ...voice, lead },
        preset,
        sampleRate,
      });
      const module = register(
        context,
        processorURL ?? new URL("./processor.mjs?no-inline", import.meta.url),
      );
      await new Promise((resolve, reject) => {
        const abort = () => reject(cancelled());
        alive.addEventListener("abort", abort, { once: true });
        module
          .then(resolve, reject)
          .finally(() => alive.removeEventListener("abort", abort));
      });
      if (alive.aborted) throw cancelled();
      const pcm = await renderer.run(data, alive);
      if (alive.aborted) throw cancelled();
      return playback(context, timing, pcm, takes);
    },
    close() {
      lifetime.abort();
      renderer.close();
      for (const take of takes) take.stop();
    },
  };
}
