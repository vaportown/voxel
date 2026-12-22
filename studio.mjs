import { parseScore } from "./score.mjs";
import { plan } from "./plan.mjs";
import { presets, rate, render } from "./singer.mjs";
import { songs } from "./examples.mjs";
import { wav } from "./wav.mjs";

const el = (id) => document.getElementById(id);
const canvas = document.querySelector("canvas"),
  score = el("score"),
  song = el("song"),
  preset = el("preset");
let context,
  ready,
  player,
  line,
  chart,
  voice,
  position = 0,
  busy = false;
for (const title in songs) song.add(new Option(title, title));
for (const name in presets)
  preset.add(new Option(name[0].toUpperCase() + name.slice(1), name));
const controls = [
  ["breath", "Breath", 0, 1, 0.01, ""],
  ["effort", "Effort", 0, 1, 0.01, ""],
  ["vibrato", "Vibrato", 0, 80, 1, " ct"],
  ["pace", "Rate", 3, 8, 0.05, " Hz"],
  ["scale", "Formants", 0.8, 1.16, 0.005, "×"],
  ["glide", "Glide", 0.005, 0.2, 0.001, " ms"],
  ["detail", "Learned vowel filter", 0, 1, 0.01, ""],
];
for (const [key, name, min, max, step, unit] of controls) {
  const label = document.createElement("label"),
    input = document.createElement("input"),
    out = document.createElement("output");
  label.append(name, out, input);
  Object.assign(input, { type: "range", id: key, min, max, step });
  input.oninput = () => {
    voice[key] = input.valueAsNumber;
    out.textContent =
      (key === "glide" ? Math.round(voice[key] * 1000) : voice[key]) + unit;
    player?.port.postMessage(voice);
  };
  document.querySelector(".controls").append(label);
}
preset.onchange = () => {
  voice = { ...presets[preset.value], detail: voice?.detail ?? 0 };
  for (const [key] of controls) {
    el(key).value = voice[key];
    el(key).oninput();
  }
};

function draw() {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    d = devicePixelRatio;
  canvas.width = w * d;
  canvas.height = h * d;
  const c = canvas.getContext("2d");
  c.scale(d, d);
  if (!chart) {
    el("time").textContent = "";
    return;
  }
  const { seconds, notes } = chart;
  el("time").textContent =
    position.toFixed(1) + " / " + seconds.toFixed(1) + " s";
  const width = Math.min(seconds, Math.max(5, w / 42));
  const start = Math.min(seconds - width, Math.max(0, position - width * 0.33));
  const x = (t) => 36 + ((t - start) / width) * (w - 48);
  const pitches = notes.map((n) => n.pitch),
    bottom = Math.min(...pitches),
    top = Math.max(...pitches);
  const y = (p) =>
    h / 2 + (((top + bottom) / 2 - p) * (h - 64)) / Math.max(5, top - bottom);
  c.font = "12px monospace";
  const names = [
    "C",
    "C♯",
    "D",
    "E♭",
    "E",
    "F",
    "F♯",
    "G",
    "A♭",
    "A",
    "B♭",
    "B",
  ];
  for (
    let p = top;
    p >= bottom;
    p -= Math.ceil(Math.max(1, ((top - bottom) * 22) / (h - 64)))
  ) {
    c.fillStyle = "#303233";
    c.fillRect(34, y(p), w - 34, 1);
    c.fillStyle = "#aaa9a4";
    c.fillText(names[p % 12] + (Math.floor(p / 12) - 1), 5, y(p) + 4);
  }
  c.beginPath();
  c.rect(34, 0, w - 34, h);
  c.clip();
  for (let i = Math.ceil(start); i <= start + width; i++) {
    c.fillStyle = "#323536";
    c.fillRect(x(i), 0, 1, h);
    c.fillStyle = "#95958e";
    c.fillText(i + "s", x(i) + 4, h - 8);
  }
  for (const [i, n] of notes.entries()) {
    if (n.end < start || n.start > start + width) continue;
    const l = x(n.start),
      r = x(n.end),
      mid = y(n.pitch),
      active = n.start <= position && position < n.end;
    if (n.hold) {
      c.strokeStyle = "#8c9959";
      c.beginPath();
      c.moveTo(l - 4, y(notes[i - 1].pitch));
      c.lineTo(l + 3, mid);
      c.stroke();
    }
    c.fillStyle = active
      ? "#e7ff80"
      : n.end <= position
        ? "#838e60"
        : "#eeece0";
    c.beginPath();
    c.roundRect(l, mid - 4, Math.max(2, r - l - 3), 8, 4);
    c.fill();
    if (!n.hold && r - l > 17)
      c.fillText(chart.lyrics[i], l, mid - 10, r - l - 2);
  }
  c.fillStyle = "#e7ff80";
  c.fillRect(x(position), 0, 1.5, h);
}

function stop() {
  if (player) {
    player.port.postMessage(null);
    player.disconnect();
    player.port.close();
    player = null;
  }
  el("play").textContent = "▶ Play";
  position = 0;
  draw();
}
function refresh() {
  stop();
  try {
    line = parseScore(score.value);
    chart = plan(line);
    chart.lyrics = line.filter((a) => a[0] !== null).map((a) => a[2]);
    el("info").textContent = "";
  } catch (err) {
    chart = null;
    el("info").textContent = err.message;
  }
  el("save").disabled = !chart;
  el("play").disabled = busy || !chart;
  draw();
}
score.oninput = () => {
  el("title").textContent = "Your score";
  refresh();
};
song.onchange = el("reset").onclick = () => {
  score.value = songs[song.value];
  el("title").textContent = "Singing voice";
  refresh();
};
el("play").onclick = async () => {
  if (player) {
    stop();
    return;
  }
  busy = true;
  el("play").disabled = true;
  try {
    context ??= new AudioContext({ sampleRate: rate });
    await context.resume();
    ready ??= context.audioWorklet.addModule("./player.mjs");
    await ready;
    if (!chart) return;
    const node = new AudioWorkletNode(context, "voxel", {
      numberOfInputs: 0,
      outputChannelCount: [1],
      processorOptions: { line, voice },
    });
    player = node;
    el("play").textContent = "■ Stop";
    el("info").textContent = "";
    node.port.onmessage = ({ data }) => {
      if (player !== node) return;
      position = data / rate;
      if (position >= Math.round(chart.seconds * rate) / rate) stop();
      else draw();
    };
    node.onprocessorerror = () => {
      if (player === node) {
        stop();
        el("info").textContent = "Audio stopped. Try Save WAV.";
      }
    };
    player.connect(context.destination);
  } catch (e) {
    stop();
    el("info").textContent = e.message;
  } finally {
    busy = false;
    el("play").disabled = !chart;
  }
};
el("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([wav(render(line, voice))], { type: "audio/wav" }),
  );
  link.download = "voxel.wav";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};
new ResizeObserver(draw).observe(canvas);
preset.onchange();
song.onchange();
