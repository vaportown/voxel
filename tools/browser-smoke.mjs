// Optional. Use an installed playwright-core and its Chromium and WebKit builds.
// All channels are inspected in memory. Nothing reaches the sound device.
import { spawn } from "node:child_process";
import { webcrypto } from "node:crypto";
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import singing from "../english-singing.mjs";

const { chromium, webkit } = createRequire(import.meta.url)("playwright-core");

// Sign two releases with identical metadata. Only the model differs.
async function fixtures() {
  const { subtle } = webcrypto;
  const key = await subtle.generateKey({ name: "ECDSA", namedCurve: "P-256" }, false, ["sign", "verify"]);
  const publicKey = new Uint8Array(await subtle.exportKey("spki", key.publicKey));
  const id = "browser-test", revision = 1;
  async function sign(model) {
    const payload = Buffer.from(JSON.stringify({
      format: "voxel-voice-v1", id, revision, language: "en", singing: model,
    }));
    const signature = await subtle.sign({ name: "ECDSA", hash: "SHA-256" }, key.privateKey, payload);
    return Buffer.concat([Buffer.from(signature), payload]);
  }
  const alternate = structuredClone(singing);
  alternate.song.layers[2].b[8] += 0.5;
  alternate.speech.layers[2].b[12] -= 0.5;
  return { pin: { id, revision, publicKey: [...publicKey] }, files: new Map([
    ["/first.vxp", await sign(singing)], ["/second.vxp", await sign(alternate)],
  ]) };
}

async function exercisePacks(pin) {
  console.debug("downloading signed voices");
  const { loadVoicePack } = await import("/packs.mjs");
  const { createVoxel } = await import("/worklet.mjs");
  const load = async path => loadVoicePack(await fetch(path), { ...pin, publicKey: new Uint8Array(pin.publicKey) });
  const first = await load("/first.vxp"), second = await load("/second.vxp");
  const line = [[53, 0.3, "ɑ"], [67, 0.2, "-"]];
  const order = [first, first, second, second, undefined, second];
  const context = new OfflineAudioContext(order.length, 48000, 48000);
  const voxel = createVoxel(context, { workers: 1 });
  try {
    const tracks = context.createChannelMerger(order.length);
    tracks.connect(context.destination);
    const takes = [];
    for (const [i, pack] of order.entries()) {
      if (!pack) await window.checkPackImports();
      console.debug("preparing voice " + i);
      const take = await voxel.prepare(line, { pack });
      take.node.connect(tracks, 0, i);
      take.start(0);
      takes.push(take);
    }
    const buffer = await context.startRendering();
    await Promise.all(takes.map(t => t.ended));
    const a = buffer.getChannelData(0), b = buffer.getChannelData(2);
    for (const [i, pack] of order.entries()) {
      const data = buffer.getChannelData(i);
      const expected = pack === second ? b : a;
      if (!data.every((x, j) => Number.isFinite(x) && x === expected[j]) ||
          !data.some(x => Math.abs(x) > 0.001))
        throw Error("Voice changed on reuse or switching at take " + i);
    }
    if (!a.some((x, i) => Math.abs(x - b[i]) > 0.001))
      throw Error("Two different packs produced the same voice");
  } finally {
    voxel.close();
  }
}

async function exerciseRecovery({ rate, processorURL }) {
  const { speech } = await import("/speech-runtime.mjs");
  const { createVoxel } = await import("/worklet.mjs");
  const context = new OfflineAudioContext(1, rate, rate);
  const voxel = createVoxel(context, { workers: 1, processorURL });
  try {
    const { line } = speech("Go.");
    const loaded = await voxel.prepare(line).then(() => true, () => false);
    if (loaded) throw Error("Expected a failed processor import");
    const [first, next] = await Promise.allSettled([
      voxel.prepare(line), voxel.prepare(line),
    ]);
    if (first.status !== "rejected") throw Error("Expected a failed speech import");
    if (next.status === "rejected") throw next.reason;
    next.value.stop();
    const studio = await voxel.prepare([[60, 0.2, "ɑ"]], { preset: "studio" });
    studio.stop();
  } finally {
    voxel.close();
  }
}

async function exercise(rate) {
  const { fromAlbum } = await import("/album.mjs");
  const { speech } = await import("/speech-runtime.mjs");
  const { createVoxel } = await import("/worklet.mjs");
  const context = new OfflineAudioContext(8, 2 * rate, rate);
  const voxel = createVoxel(context, { workers: 1 });
  const parts = fromAlbum({ duration: 0.5, phrases: [{ notes: [
    [0.04, 0.26, 72, 67, 60, 48, "ɑ"],
    [0.30, 0.15, 74, 69, 62, 50, "-"],
  ] }] });
  try {
    const tracks = context.createChannelMerger(8);
    tracks.connect(context.destination);
    // Build the spatial graph first so the browser can load its HRTF
    // responses while the worker prepares the five dry signals.
    const panners = ["equalpower", "HRTF"].map((panningModel, i) => {
      const pan = new PannerNode(context, { panningModel, positionX: -1, positionZ: -1 });
      const stereo = context.createChannelSplitter(2);
      pan.connect(stereo);
      stereo.connect(tracks, 0, 4 + 2 * i);
      stereo.connect(tracks, 1, 5 + 2 * i);
      return pan;
    });
    console.debug("preparing the choir");
    const choir = await Promise.all(parts.map(({ line, lead }) =>
      voxel.prepare(line, { lead })));
    choir.forEach((take, i) => take.node.connect(tracks, 0, i));
    const { line } = speech("Take me home.");
    console.debug("preparing speech");
    const spoken = await voxel.prepare(line, { lead: 0, preset: "fd1" });
    for (const pan of panners) spoken.node.connect(pan);

    const takes = [...choir, spoken];
    const errors = [];
    const cues = [];
    for (const take of takes) {
      take.node.addEventListener("processorerror", () => errors.push("processor error"));
      const when = take === spoken ? 0.613 : 0.073;
      take.start(when);
      if (take.startTime === null || Math.abs(take.startTime - when) > 1 / rate ||
          !take.phones.length || take.phoneAt(when - 0.01) !== null)
        throw Error("Incorrect scheduled start or missing phone timeline");
      for (const phone of take.phones) {
        const t = take.startTime + (phone.start + phone.end) / 2;
        const active = take.phoneAt(t);
        if (active?.ipa !== phone.ipa || active?.startFrame !== phone.startFrame)
          throw Error("Lip sync mismatch at " + t);
      }
      // Check a vowel against its written onset independently of the worker timeline.
      const t = when + (take === spoken ? line[0][3].onset : 0.04) + 0.03;
      if (take.phoneAt(t)?.ipa !== (take === spoken ? "e" : "ɑ"))
        throw Error("Wrong vowel at " + t);
      cues.push(Math.round(t * rate));
    }
    console.debug("rendering offline");
    const buffer = await context.startRendering();
    console.debug("waiting for ended");
    await Promise.all(takes.map(t => t.ended));
    if (errors.length) throw Error(errors.join(", "));
    const levels = Array.from({ length: 8 }, (_, i) => {
      const data = buffer.getChannelData(i);
      const take = choir[i] ?? spoken;
      const cue = cues[Math.min(i, 4)];
      // The HRTF convolution has a short delay and a tail after the dry take.
      const hrtf = i >= 6;
      if (!data.subarray(cue - 128, cue + (hrtf ? 1024 : 128)).some(x => Math.abs(x) > 0.0001))
        throw Error("Silent vowel on channel " + i);
      const end = take.duration + (hrtf ? 0.1 : 1 / rate);
      let power = 0;
      for (let k = 0; k < data.length; k++) {
        const t = k / rate - take.startTime;
        if (data[k] && (t < -1 / rate || t > end))
          throw Error("Audio outside the scheduled interval on channel " + i);
        power += data[k] ** 2;
      }
      const rms = Math.sqrt(power / data.length);
      if (!Number.isFinite(rms) || rms < 0.0001) throw Error("Silent or invalid channel " + i);
      return rms;
    });
    if (levels[4] <= levels[5] || levels[6] <= levels[7]) throw Error("Speech was not panned left");
    const direct = buffer.getChannelData(4);
    if (buffer.getChannelData(6).every((x, i) => x === direct[i]))
      throw Error("HRTF reproduced the equal-power channel unchanged");
    return levels.map(x => x.toFixed(4)).join(" ");
  } finally {
    voxel.close();
  }
}

// Playwright cannot intercept a worklet module in Chromium. Serve the processor
// from a second origin that can fail once.
const processor = readFileSync(new URL("../processor.mjs", import.meta.url));
let fault = null;
const assets = createServer((_, response) => {
  const { status = 200, body = processor } = fault ?? {};
  fault = null;
  response.writeHead(status, {
    "Access-Control-Allow-Origin": "*", "Content-Type": "text/javascript",
  }).end(body);
});
await new Promise(resolve => assets.listen(0, "127.0.0.1", resolve));
const processorURL = `http://127.0.0.1:${assets.address().port}/processor.mjs`;

const { pin, files } = await fixtures();
const server = spawn(process.execPath, [fileURLToPath(new URL("../serve.mjs", import.meta.url)), "0"],
  { stdio: ["ignore", "pipe", "inherit"] });
try {
  const lines = createInterface({ input: server.stdout });
  const { value: origin } = await lines[Symbol.asyncIterator]().next();
  if (!origin) throw Error("Voxel server exited before listening");
  for (const engine of [chromium, webkit]) {
    const browser = await engine.launch({ headless: true });
    try {
      for (const rate of [44100, 48000]) {
        const page = await browser.newPage();
        let timer, stage = "loading modules";
        const requests = new Set();
        page.on("request", req => requests.add(new URL(req.url()).pathname));
        await page.exposeFunction("checkPackImports", () => {
          if (page.workers().length !== 1 || !requests.has("/singing-engine.mjs"))
            throw Error("Expected one external singing worker");
          for (const path of ["/english-singing.mjs", "/song-profile.mjs", "/contour-profile.mjs",
            "/english-speech.mjs", "/contacts-profile.mjs", "/cpu/weights.mjs"])
            if (requests.has(path)) throw Error("External voice also fetched " + path);
        });
        page.on("console", message => { stage = message.text(); });
        const failure = rate === 44100 ? { body: "export const" } : { status: 503, body: "" };
        let interrupt = false;
        await page.route("**/*", route => {
          const url = route.request().url();
          if (url.startsWith(processorURL)) return route.continue();
          if (!url.startsWith(origin + "/")) return route.abort();
          if (interrupt && url === origin + "/cpu/ensemble.mjs") {
            interrupt = false;
            return route.fulfill({ contentType: "text/javascript", ...failure });
          }
          const body = files.get(new URL(url).pathname);
          return body ? route.fulfill({ contentType: "application/octet-stream", body }) : route.continue();
        });
        // Open a module as text to use the server origin without loading the studio.
        // Chromium blocks other local origins if the route supplies the document.
        await page.goto(origin + "/plan.mjs");
        try {
          const timeout = new Promise((_, reject) => {
            timer = setTimeout(() => reject(Error([engine.name(), rate, "stalled", stage].join(" "))), 30000);
          });
          if (rate === 48000) {
            await Promise.race([page.evaluate(exercisePacks, pin), timeout]);
            if (!requests.has("/english-singing.mjs")) throw Error("Missing bundled singing fallback");
            console.log(engine.name(), "signed packs, reuse, switching, and default passed");
          }
          interrupt = true;
          fault = failure;
          await Promise.race([page.evaluate(exerciseRecovery, { rate, processorURL }), timeout]);
          if (interrupt || fault) throw Error("Did not interrupt both imports");
          const rms = await Promise.race([page.evaluate(exercise, rate), timeout]);
          console.log(engine.name(), rate, "Hz, channel RMS", rms);
        } finally {
          clearTimeout(timer);
          await page.close();
        }
      }
    } finally {
      await browser.close();
    }
  }
} finally {
  server.kill();
  assets.close();
}
