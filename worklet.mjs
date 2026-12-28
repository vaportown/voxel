import { weightsFor } from "./pack-state.mjs";
import { timeline } from "./plan.mjs";

const registrations = new WeakMap();
const cancelled = () =>
  new DOMException("Voxel preparation cancelled.", "AbortError");

// A context remembers its response for each module address, even a failed one.
// After a failure, a new fragment lets the next take request the same file again.
function register(context, url) {
  let registration = registrations.get(context);
  if (!registration)
    registrations.set(context, (registration = { failures: 0 }));
  const { failures } = registration;
  registration.module ??= context.audioWorklet
    .addModule(failures ? `${url}#retry-${failures}` : url)
    .catch((error) => {
      registration.module = null;
      registration.failures++;
      throw error;
    });
  return registration.module;
}

// One job at a time in each module worker. Cancelling an in-flight synchronous
// render requires terminating that worker. Other voices can keep rendering.
function pool(limit, url) {
  const idle = [],
    queue = [];
  const active = new Set();
  const loaded = new WeakMap();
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
          if (data.error) finish(job, new Error(data.error), null, data.restart);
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
        const { weights } = job.data;
        const reuse = weights && loaded.get(worker) === weights;
        worker.postMessage(
          reuse ? { ...job.data, weights: "reuse" } : job.data,
        );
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
      if (error || !job.data.weights) loaded.delete(job.worker);
      else loaded.set(job.worker, job.data.weights);
      if (terminate) job.worker.terminate();
      else idle.push(job.worker);
    }
    if (error) job.reject(error);
    else job.resolve(pcm);
    // Only an active cancellation frees a slot. Let the caller finish
    // cancelling the batch before starting a replacement in that slot.
    if (job.signal.aborted) {
      if (job.worker && queue.length) queueMicrotask(pump);
    } else pump();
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
  { workers = 2, processorURL, workerURL, pack: defaultPack } = {},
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
      {
        preset,
        voice = {},
        lead = voice.lead ?? 0.2,
        signal,
        pack = defaultPack,
      } = {},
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
      const mode = line.some((row) => row.length === 4) ? "speech" : "singing";
      data.weights = weightsFor(pack, mode);
      if (data.weights && preset === "physical")
        throw Error("The physical preset does not use a voice pack.");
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
