import { createServer } from "node:http";
import { readFileSync } from "node:fs";
const files = new Map(
  [
    "index.html",
    "accents.mjs",
    "contrasts.mjs",
    "listen.html",
    "listen.mjs",
    "examples.mjs",
    "score.mjs",
    "english.mjs",
    "speech.mjs",
    "speech-runtime.mjs",
    "retime.mjs",
    "prosody.mjs",
    "timing.mjs",
    "rhythm.mjs",
    "delivery-profile.mjs",
    "studio.mjs",
    "plan.mjs",
    "tract.mjs",
    "singer.mjs",
    "envelope.mjs",
    "profile.mjs",
    "singing-profile.mjs",
    "contour.mjs",
    "contacts.mjs",
    "contour-profile.mjs",
    "contacts-profile.mjs",
    "song-profile.mjs",
    "trajectory.mjs",
    "voice.mjs",
    "quality.mjs",
    "clarity.mjs",
    "player.mjs",
    "worklet.mjs",
    "render-worker.mjs",
    "processor.mjs",
    "native-rate.mjs",
    "singing.mjs",
    "singing-core.mjs",
    "studio-singing.mjs",
    "harmonics.mjs",
    "releases.mjs",
    "album.mjs",
    "packs.mjs",
    "pack-format.mjs",
    "pack-render.mjs",
    "pack-state.mjs",
    "english-speech.mjs",
    "english-singing.mjs",
    "speech-engine.mjs",
    "singing-engine.mjs",
    "cpu-speech.mjs",
    "speech-release.mjs",
    "cpu/acoustic.mjs",
    "cpu/ensemble.mjs",
    "cpu/field.mjs",
    "cpu/waveform.mjs",
    "cpu/weights.mjs",
    "wav.mjs",
  ].map((file) => ["/" + file, readFileSync(new URL(file, import.meta.url))]),
);
createServer((req, res) => {
  const path = req.url === "/" ? "/index.html" : req.url.split("?")[0];
  if (!files.has(path)) return res.writeHead(404).end();
  res.writeHead(200, {
    "content-type":
      (path.endsWith(".html") ? "text/html" : "text/javascript") +
      "; charset=utf-8",
  });
  res.end(files.get(path));
}).listen(Number(process.argv[2] ?? 8080), "127.0.0.1", function () {
  console.log("http://127.0.0.1:" + this.address().port);
});
