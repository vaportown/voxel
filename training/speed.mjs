import { cpus } from "node:os";
import { rate } from "../singer.mjs";
import { speech } from "../speech.mjs";
import { createVoice } from "../voice.mjs";

const text = "The puppy took my toast. Please pass the soup.";
const block = new Float32Array(128);
const settings = { lead: 0 };
const voices = [
  { name: "Classic", filter: undefined, runs: [] },
  { name: "Contacts", filter: "contacts", runs: [] },
  { name: "Source", filter: "source", runs: [] },
];

function measure(filter) {
  const start = performance.now();
  const { line } = speech(text);
  const stream = createVoice(line, settings, filter);
  let first;
  while (stream.read(block)) {
    if (first === undefined && block.some((x) => Math.abs(x) > 0))
      first = performance.now();
  }
  const elapsed = performance.now() - start;
  if (first === undefined) throw Error("Speech produced no nonzero samples.");
  const seconds = stream.frames / rate;
  return { latency: first - start, speed: (1000 * seconds) / elapsed, seconds };
}

// Discard one warm-up per voice and alternate which model runs first.
for (let i = 0; i <= 5; i++) {
  for (const voice of i % 2 ? voices.toReversed() : voices) {
    const take = measure(voice.filter);
    if (i) voice.runs.push(take);
  }
}

console.log(
  `Node ${process.version} · ${cpus()[0]?.model ?? process.arch} · ${text}`,
);
console.log("Median of 5 warm runs including planning · 0.2 s lead removed");
for (const { name, runs } of voices) {
  const median = (key) => runs.map((r) => r[key]).sort((a, b) => a - b)[2];
  console.log(
    `${name} · ${median("latency").toFixed(2)} ms to first nonzero 128-frame block` +
      ` · ${median("seconds").toFixed(3)} s streamed at ${median("speed").toFixed(2)}× real time`,
  );
}
