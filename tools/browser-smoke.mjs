// Optional. Use an installed playwright-core and its Chromium and WebKit builds.
// The eight channels are inspected in memory. Nothing reaches the sound device.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

const { chromium, webkit } = createRequire(import.meta.url)("playwright-core");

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
        page.on("console", message => { stage = message.text(); });
        // Use a blank document on the server origin without loading the studio.
        await page.route("**/*", route => {
          const url = route.request().url();
          if (url === origin + "/")
            return route.fulfill({ contentType: "text/html", body: "<!doctype html>" });
          return url.startsWith(origin + "/") ? route.continue() : route.abort();
        });
        await page.goto(origin);
        try {
          const timeout = new Promise((_, reject) => {
            timer = setTimeout(() => reject(Error([engine.name(), rate, "stalled", stage].join(" "))), 30000);
          });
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
}
