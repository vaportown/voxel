// Render one search round per process. The parent supplies only training
// phrases and owns the temporary directory for the recognizer's 24 kHz PCM.
import { readFileSync, writeFileSync } from "node:fs";
import { endianness } from "node:os";
import { join } from "node:path";
import { speech } from "../speech.mjs";
import { rate, render } from "../singer.mjs";

const { settings, phrases } = JSON.parse(readFileSync(0, "utf8"));
const measurements = [];
for (const options of settings) {
  for (const text of phrases) {
    const { line, guesses } = speech(text, options.speech);
    if (guesses.length || rate !== 24000)
      throw Error("Search requires dictionary coverage and 24 kHz audio.");
    const pcm = render(line, options.voice);
    let energy = 0;
    for (const x of pcm) energy += x * x;
    const rms = Math.sqrt(energy / pcm.length);
    if (!Number.isFinite(rms) || rms < 0.001)
      throw Error("Invalid search waveform.");
    const bytes = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength);
    if (endianness() === "BE") bytes.swap32();
    writeFileSync(join(process.argv[2], measurements.length + ".f32"), bytes);
    measurements.push([pcm.length / rate, rms]);
  }
}
process.stdout.write(JSON.stringify(measurements));
