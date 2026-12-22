import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { rate, render } from "../../singer.mjs";
import { wav } from "../../wav.mjs";
import { fit, predict, network } from "./model.mjs";

// Public-domain melodies in C major, in semitones above middle C.
// Keep repeated notes but discard rhythm. Split by tune before transposing.
const train = {
  twinkle: [0,0,7,7,9,9,7,5,5,4,4,2,2,0],
  joy: [4,4,5,7,7,5,4,2,0,0,2,4,4,2,2,4,4,5,7,7,5,4,2,0,0,2,4,2,0,0],
  row: [0,0,0,2,4,4,2,4,5,7,12,12,12,7,7,7,4,4,4,0,0,0,7,5,4,2,0],
  bells: [4,4,4,4,4,4,4,7,0,2,4,5,5,5,5,5,4,4,4,4,2,2,4,2,7],
};
const test = {
  jacques: [0,2,4,0,0,2,4,0,4,5,7,4,5,7,7,9,7,5,4,0,7,9,7,5,4,0,0,-5,0,0,-5,0],
  mary: [4,2,0,2,4,4,4,2,2,2,4,7,7,4,2,0,2,4,4,4,4,2,2,4,2,0],
  scale: [12,11,9,7,5,4,2,0,7,9,9,11,11,12],
};
const transpose = (notes, key) => notes.map(n => n + key);
const training = [60, 65].flatMap(key => Object.values(train).map(t => transpose(t, key)));
const output = process.argv[2];
mkdirSync(output, { recursive: true });
const save = (name, data) => writeFileSync(join(output, name), data);
const systems = { repeat: context => context[2] };
for (const [name, relative] of [["absolute", false], ["interval", true]]) {
  const model = fit(training, relative);
  save(name + ".i8", model);
  console.log(name, model.byteLength, "bytes");
  const net = network(relative);
  net.train(model);
  if (!net.weights.every(Number.isFinite)) throw Error("Nonfinite weights");
  save(name + ".f32", new Uint8Array(net.weights.buffer));
  console.log(name, net.weights.byteLength, "network bytes");
  systems[name + "Net"] = net.next;
  systems[name] = context => predict(model, context, relative);
}

function evaluate(tunes, keys, next) {
  let count = 0, exact = 0, error = 0;
  for (const key of keys) {
    for (const notes of Object.values(tunes)) {
      const tune = transpose(notes, key);
      for (let i = 3; i < tune.length; i++) {
        const delta = Math.abs(next(tune.slice(i - 3, i)) - tune[i]);
        count++;
        exact += Number(delta === 0);
        error += delta;
      }
    }
  }
  return { count, exact, meanSemitones: error / count };
}

// Play the same pitch sequence on a decaying sine and Voxel's singer.
function instrument(notes) {
  const frames = rate * 0.4;
  return Float32Array.from({ length: frames * notes.length }, (_, i) => {
    const hz = 440 * 2 ** ((notes[Math.floor(i / frames)] - 69) / 12);
    const t = (i % frames) / rate;
    return 0.4 * Math.sin(2 * Math.PI * hz * t) * Math.exp(-9 * t)
      * Math.min(1, t * 200, (0.4 - t) * 100);
  });
}

const results = {};
for (const [name, next] of Object.entries(systems)) {
  const notes = transpose(test.jacques.slice(0, 3), 62);
  while (notes.length < 12) notes.push(next(notes.slice(-3)));
  const line = notes.map(n => [n, 0.4, "lɑ"]);
  const voice = render(line);
  const keys = instrument(notes);
  for (const pcm of [voice, keys]) {
    if (!pcm.some(x => Math.abs(x) > 0.001)) throw Error("Silent render");
  }
  save(name + "-voice.wav", wav(voice));
  save(name + "-keys.wav", wav(keys));
  results[name] = {
    familiarNewKey: evaluate(train, [62, 63, 67], next),
    unfamiliarKnownKey: evaluate(test, [60, 65], next),
    unfamiliarNewKey: evaluate(test, [62, 63, 67], next),
    freeRun: notes,
  };
}
const report = JSON.stringify(results, null, 2);
console.log(report);
save("results.json", report + "\n");
