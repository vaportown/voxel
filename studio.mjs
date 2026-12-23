import { parseDictionary } from "./english.mjs";
import { retime } from "./retime.mjs";
import { speech } from "./speech.mjs";
import { parseScore } from "./score.mjs";
import { diphthongs, plan, syllabics, vowel } from "./plan.mjs";
import { presets, rate } from "./singer.mjs";
import { renderVoice } from "./voice.mjs";
import { songs } from "./examples.mjs";
import { wav } from "./wav.mjs";

const el = (id) => document.getElementById(id);
const canvas = document.querySelector("canvas"),
  score = el("score"),
  song = el("song"),
  voicePreview = el("voicePreview"),
  preset = el("preset");
const texts = {
  "Hello, world": "Hello, world! This is Voxel. Can you hear me?",
  "Good morning": "Good morning. How did you sleep?",
  "Consonant transitions": "The puppy took my toast. Please pass the soup.",
  "Sustained vowels": "/ɑː/ /iː/ /uː/.",
  "Water glasses": "Please bring two glasses of water.",
  "Held-out speech": "Did you lock the garage? The kettle is whistling again.",
  "The sun is shining": "The sun is shining. Where are you going?",
  "Coming home": "Are you coming home?",
  "IPA stress": "/hə.ˈloʊ/ /ˌɪn.tə.ˈneɪ.ʃən/.",
  Pronunciation: "Water is better. My dog is at the park. Hear her voice.",
  "Taps and closures": "/ˈwɔ.ɾɚ/ /ˈwɔ.tɚ/ /ˈbʌ.ʔn̩/ /ˈbʌ.tən/.",
  "Vowel contrasts": "/bɜːd/ /bɝd/ /bɛd/ /bɛ̃d/.",
  "Every voice": "Every voice can speak and sing.",
};
const spoken = {
  examples: texts,
  accent: "default",
  preset: "lyric",
  voice: { ...presets.lyric, detail: 1, articulation: 1 },
};
const sung = {
  examples: songs,
  accent: "default",
  preset: "lyric",
  voice: { ...presets.lyric, detail: 0, resonance: 0, articulation: 1 },
};
const delivery = {
  speed: 1,
  pitch: 175,
  expression: 1,
  intonation: el("intonation").value,
  delivery: el("delivery").value,
  rhythm: 1,
  dictionary: null,
};
let mode,
  context,
  ready,
  player,
  preview,
  line,
  chart,
  position = 0,
  playback = 0;

for (const name in presets)
  preset.add(new Option(name[0].toUpperCase() + name.slice(1), name));

const voiceHints = {
  breath: "Adds audible airflow.",
  effort: "Makes the tone firmer.",
  scale: "Shifts vowel resonances.",
  roughness: "Adds a raspy texture.",
};

function slider(container, [key, name, min, max, step, unit], update) {
  const label = document.createElement("label"),
    input = document.createElement("input"),
    out = document.createElement("output");
  Object.assign(input, { type: "range", id: key, min, max, step });
  input.setAttribute("aria-label", name);
  label.htmlFor = key;
  if (["articulation", "glide", "detail", "resonance"].includes(key))
    label.className = "wide";
  label.append(name, out, input);
  if (voiceHints[key]) {
    const hint = document.createElement("span");
    hint.className = "hint";
    hint.id = key + "Hint";
    hint.textContent = voiceHints[key];
    input.setAttribute("aria-describedby", hint.id);
    label.append(hint);
  }
  el(container).append(label);
  function display(x) {
    input.value = x;
    out.textContent = (key === "glide" ? Math.round(x * 1000) : x) + unit;
    input.setAttribute("aria-valuetext", out.textContent);
  }
  input.oninput = () => {
    display(input.valueAsNumber);
    update(input.valueAsNumber);
  };
  return (settings) => {
    label.hidden = !Object.hasOwn(settings, key);
    if (!label.hidden) display(settings[key]);
  };
}

const deliveryControls = [
  ["speed", "Speed", 0.65, 1.6, 0.01, "×"],
  ["pitch", "Pitch", 115, 240, 1, " Hz"],
  ["expression", "Expression", 0, 1.5, 0.01, ""],
  ["rhythm", "Rhythm", 0, 1, 0.01, ""],
].map((spec) =>
  slider("prosody", spec, (value) => {
    delivery[spec[0]] = value;
    syncComparison();
    refresh();
  }),
);

const controls = [
  ["breath", "Breath", 0, 1, 0.01, ""],
  ["effort", "Effort", 0, 1, 0.01, ""],
  ["scale", "Formants", 0.8, 1.16, 0.005, "×"],
  ["roughness", "Roughness", 0, 1, 0.01, ""],
  ["articulation", "Articulation", 0, 1, 0.01, ""],
  ["glide", "Glide", 0.005, 0.2, 0.001, " ms"],
  ["vibrato", "Vibrato", 0, 80, 1, " ct"],
  ["pace", "Rate", 3, 8, 0.05, " Hz"],
  ["detail", "Learned vowel filter", 0, 1, 0.01, ""],
  ["resonance", "Sung vowels", 0, 1, 0.01, ""],
].map((spec) =>
  slider("voice", spec, (value) => {
    changeVoice({ [spec[0]]: value });
    if (spec[0] === "articulation") syncComparison();
  }),
);
function changeVoice(changes) {
  Object.assign(mode.voice, changes);
  if (softEnding() && !preview && ("breath" in changes || "effort" in changes))
    stop();
  else player?.port.postMessage(changes);
}
el("voiceReset").onclick = () => {
  const defaults = {};
  for (const key of Object.keys(voiceHints)) defaults[key] = presets.lyric[key];
  changeVoice(defaults);
  syncVoice();
};
voicePreview.onclick = () => {
  if (preview === voicePreview) return stop();
  const notes =
    mode === spoken
      ? retime(speech("/ɑː/", { ...delivery, intonation: "level" }).line, 4.2)
      : [[60, 4, "ɑ"]];
  play(notes, plan(notes).seconds, voicePreview);
};

function syncComparison() {
  const matches = (level) =>
    delivery.rhythm === level && spoken.voice.articulation === level;
  el("original").setAttribute("aria-pressed", String(matches(0)));
  el("contextual").setAttribute("aria-pressed", String(matches(1)));
}
function useContour() {
  if (mode === spoken) {
    if (!el("contour").checked) return false;
    const filter = el("clarity").value;
    return filter === "off" ? true : filter;
  }
  const value = el("sungContour").value;
  return value === "sung" ? "sung" : value === "speech";
}
el("seconds").oninput = el("ending").onchange = refresh;

function softEnding() {
  return mode === spoken && ["soft", "both"].includes(el("ending").value);
}

function takeVoice() {
  if (!softEnding()) return mode.voice;
  const n = chart.notes.length;
  const { breath, effort } = mode.voice;
  return {
    ...mode.voice,
    curves: {
      breath: [
        [n - 1, breath],
        [n, breath + 0.7 * (1 - breath)],
      ],
      effort: [
        [n - 1, effort],
        [n, effort * 0.25],
      ],
    },
  };
}

el("contour").onchange = () => {
  el("clarity").disabled = !el("contour").checked;
  refresh();
};
el("clarity").onchange = el("sungContour").onchange = refresh;
el("accent").onchange = (event) => {
  mode.accent = event.target.value;
  refresh();
};
el("delivery").onchange = (event) => {
  delivery.delivery = event.target.value;
  refresh();
};
el("intonation").onchange = (event) => {
  delivery.intonation = event.target.value;
  refresh();
};

function sounds(container, name, symbols) {
  const group = document.createElement("div");
  group.className = "sounds";
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", name);
  const heading = document.createElement("span");
  heading.textContent = name;
  group.append(heading);
  for (const symbol of symbols) {
    const button = document.createElement("button");
    button.textContent = button.dataset.ipa = symbol;
    button.onclick = () => audition(button);
    group.append(button);
  }
  el(container).append(group);
}
sounds("ipaVowels", "Vowels", Object.keys(vowel));
sounds("ipaVowels", "Diphthongs", diphthongs);
sounds("ipaSyllabics", "Syllabic consonants", syllabics);
sounds("ipaConsonants", "Stops", "pbtdkɡʔ");
sounds("ipaConsonants", "Tap", "ɾ");
sounds("ipaConsonants", "Fricatives", "fvθðszʃʒh");
sounds("ipaConsonants", "Affricates", ["tʃ", "dʒ"]);
sounds("ipaConsonants", "Nasals", "mnŋ");
sounds("ipaConsonants", "Approximants", "lɹwj");

function labelSounds() {
  const before = el("ipaPosition").value === "before";
  for (const button of el("ipa").querySelectorAll("button")) {
    const sound = button.dataset.ipa;
    let syllable = sound;
    if (el("ipaConsonants").contains(button)) {
      syllable = before ? sound + "ɑ" : "ɑ" + sound;
    } else if (el("ipaVowels").contains(button)) {
      if (el("nasal").checked) syllable = sound[0] + "\u0303" + sound.slice(1);
      button.textContent = syllable;
    }
    button.dataset.syllable = syllable;
    button.title = "Play /" + syllable + "/";
    button.setAttribute("aria-label", button.title);
  }
}
labelSounds();
el("nasal").onchange = el("ipaPosition").onchange = () => {
  if (preview && preview !== voicePreview) stop();
  labelSounds();
};
el("ipa").ontoggle = () => {
  if (!el("ipa").open && preview && preview !== voicePreview) stop();
};
function audition(button) {
  const ipa = button.dataset.syllable;
  try {
    const notes =
      mode === spoken
        ? speech("/" + ipa + "/", delivery).line
        : [[60, 0.9, ipa]];
    play(notes, plan(notes).seconds, button);
  } catch (error) {
    stop();
    el("ipaStatus").textContent = error.message;
  }
}

function compare(level) {
  if (delivery.rhythm === level && spoken.voice.articulation === level) return;
  delivery.rhythm = spoken.voice.articulation = level;
  syncVoice();
  refresh();
}
el("original").onclick = () => compare(0);
el("contextual").onclick = () => compare(1);
function syncVoice() {
  preset.value = mode.preset;
  const visible = { ...mode.voice };
  if (mode === spoken) {
    delete visible.vibrato;
    delete visible.pace;
    delete visible.glide;
    for (const sync of deliveryControls) sync(delivery);
    syncComparison();
  }
  for (const sync of controls) sync(visible);
}
el("study").onclick = () => {
  Object.assign(sung.voice, { resonance: 1, vibrato: 56, pace: 5.05 });
  syncVoice();
  player?.port.postMessage(sung.voice);
};
preset.onchange = () => {
  mode.preset = preset.value;
  changeVoice(presets[mode.preset]);
  syncVoice();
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
  const { seconds, notes, bottom, top } = chart;
  el("time").textContent =
    position.toFixed(1) + " / " + seconds.toFixed(1) + " s";
  const width = Math.min(seconds, Math.max(5, w / 42));
  const start = Math.min(seconds - width, Math.max(0, position - width * 0.33));
  const margin = mode === spoken ? 56 : 36;
  const x = (t) => margin + ((t - start) / width) * (w - margin - 12);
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
    c.fillRect(margin, y(p), w - margin, 1);
    c.fillStyle = "#b5b5af";
    const label =
      mode === spoken
        ? Math.round(440 * 2 ** ((p - 69) / 12)) + " Hz"
        : names[p % 12] + (Math.floor(p / 12) - 1);
    c.fillText(label, 6, y(p) + 4);
  }
  c.beginPath();
  c.rect(margin, 0, w - margin, h);
  c.clip();
  for (let i = Math.ceil(start); i <= start + width; i++) {
    c.fillStyle = "#323536";
    c.fillRect(x(i), 0, 1, h);
    c.fillStyle = "#aaa9a4";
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
        ? "#919d68"
        : "#eeece0";
    c.beginPath();
    if (n.speech) {
      // Match the two smoothstep segments the voice plays for each syllable.
      const [a, b, z] = n.speech.pitch.map(y);
      const m = (l + r) / 2,
        step = (r - l) / 6;
      c.strokeStyle = c.fillStyle;
      c.lineWidth = active ? 4 : 2.5;
      c.lineCap = "round";
      c.moveTo(l, a);
      c.bezierCurveTo(l + step, a, m - step, b, m, b);
      c.bezierCurveTo(m + step, b, r - step, z, r, z);
      c.stroke();
      c.beginPath();
      c.arc(m, b, active ? 4 : 3, 0, Math.PI * 2);
      c.fill();
    } else {
      c.roundRect(l, mid - 4, Math.max(2, r - l - 3), 8, 4);
      c.fill();
    }
    if (!n.hold && r - l > 17) {
      const above = n.speech ? Math.min(...n.speech.pitch.map(y)) : mid;
      c.fillText(chart.lyrics[i], l, above - 10, r - l - 2);
    }
  }
  c.fillStyle = "#e7ff80";
  c.fillRect(x(position), 0, 1.5, h);
}

function stop() {
  playback++;
  if (preview) {
    preview.removeAttribute("data-playing");
    if (preview === voicePreview) voicePreview.textContent = "▶ Play /ɑ/";
    preview = null;
  }
  el("ipaStatus").textContent = "";
  el("voiceStatus").textContent = "";
  if (player) {
    player.port.postMessage(null);
    player.disconnect();
    player.port.close();
    player = null;
  }
  el("play").textContent = "▶ Play";
  el("play").disabled = !chart;
  position = 0;
  draw();
}
function refresh() {
  stop();
  el("guesses").textContent = "";
  try {
    if (mode === spoken) {
      const result = speech(score.value, { ...delivery, accent: mode.accent });
      line = result.line;
      const length = el("seconds");
      const hold = ["hold", "both"].includes(el("ending").value);
      if (length.validity.badInput) throw Error("Enter a duration in seconds.");
      if (length.value || hold) {
        const original = plan(line);
        const n = original.notes.length;
        line = retime(
          line,
          length.value ? length.valueAsNumber : original.seconds,
          { weights: hold && n > 1 ? { [n - 1]: 2 } : {} },
        );
      }
      if (result.guesses.length)
        el("guesses").textContent =
          "Voxel guessed the pronunciation of " +
          result.guesses.join(", ") +
          ".";
    } else {
      line = parseScore(score.value, { accent: mode.accent });
    }
    chart = plan(line);
    chart.lyrics = line.filter((a) => a[0] !== null).map((a) => a[2]);
    const pitches = chart.notes.flatMap((n) => n.speech?.pitch ?? n.pitch);
    chart.bottom = Math.floor(Math.min(...pitches));
    chart.top = Math.ceil(Math.max(...pitches));
    el("info").textContent = "";
  } catch (err) {
    chart = null;
    el("info").textContent = err.message;
  }
  el("save").disabled = !chart;
  el("play").disabled = !chart;
  draw();
}

function selectMode(next) {
  if (mode === next) return;
  if (mode) {
    mode.draft = score.value;
    mode.choice = song.value;
  }
  mode = next;
  el("accent").value = mode.accent;
  const speaking = mode === spoken;
  el("speech").setAttribute("aria-pressed", String(speaking));
  el("singing").setAttribute("aria-pressed", String(!speaking));
  el("title").textContent = speaking ? "Intonation" : "Melody";
  el("editorLabel").textContent = speaking ? "Text" : "Score";
  el("reset").textContent = speaking ? "Reset text" : "Reset score";
  el("spoken").hidden = !speaking;
  el("notation").hidden = el("sungHelp").hidden = speaking;
  song.setAttribute("aria-label", speaking ? "Example text" : "Example score");
  song.replaceChildren(
    ...Object.keys(mode.examples).map((title) => new Option(title, title)),
  );
  if (mode.choice) song.value = mode.choice;
  score.classList.toggle("notation", !speaking);
  score.rows = speaking ? 4 : 5;
  score.value = mode.draft ?? mode.examples[song.value];
  syncVoice();
  refresh();
}
el("speech").onclick = () => selectMode(spoken);
el("singing").onclick = () => selectMode(sung);
score.oninput = refresh;
song.onchange = el("reset").onclick = () => {
  score.value = mode.examples[song.value];
  refresh();
};

function useDictionary(dictionary) {
  delivery.dictionary = dictionary;
  el("fileName").textContent = !dictionary
    ? "Optional local dictionary"
    : dictionary.size === 1
      ? "1 entry loaded"
      : dictionary.size.toLocaleString() + " entries loaded";
  el("remove").hidden = !dictionary;
  el("fileError").textContent = "";
  if (mode === spoken) refresh();
}
el("dictionary").onchange = async (event) => {
  const input = event.target;
  const file = input.files[0];
  if (!file) return;
  input.disabled = el("remove").disabled = true;
  el("fileError").textContent = "Reading dictionary…";
  try {
    useDictionary(parseDictionary(await file.text()));
  } catch (err) {
    el("fileError").textContent = err.message;
  } finally {
    input.value = "";
    input.disabled = el("remove").disabled = false;
  }
};
el("remove").onclick = () => useDictionary(null);

el("play").onclick = () => {
  if (player && !preview) stop();
  else if (chart) play(line, chart.seconds);
};
async function play(notes, seconds, button) {
  stop();
  const take = playback;
  const status = el(
    button === voicePreview ? "voiceStatus" : button ? "ipaStatus" : "info",
  );
  preview = button;
  if (!button) el("play").disabled = true;
  try {
    context ??= new AudioContext({ sampleRate: rate });
    await context.resume();
    if (take !== playback) return;
    ready ??= context.audioWorklet.addModule("./player.mjs").catch((error) => {
      ready = null;
      throw error;
    });
    await ready;
    if (take !== playback) return;
    const node = new AudioWorkletNode(context, "voxel", {
      numberOfInputs: 0,
      outputChannelCount: [1],
      processorOptions: {
        line: notes,
        voice: button ? mode.voice : takeVoice(),
        contour: useContour(),
      },
    });
    player = node;
    if (button) {
      button.dataset.playing = "";
      if (button === voicePreview) button.textContent = "■ Stop /ɑ/";
      else status.textContent = "Playing /" + button.dataset.syllable + "/";
    } else {
      el("play").textContent = "■ Stop";
      el("play").disabled = false;
      status.textContent = "";
    }
    node.port.onmessage = ({ data }) => {
      if (player !== node) return;
      if (data >= Math.round(seconds * rate)) stop();
      else if (!button) {
        position = data / rate;
        draw();
      }
    };
    node.onprocessorerror = () => {
      if (player === node) {
        stop();
        status.textContent = button
          ? "Preview stopped."
          : "Audio stopped. Try Save WAV.";
      }
    };
    player.connect(context.destination);
  } catch (e) {
    if (take !== playback) return;
    stop();
    status.textContent = e.message;
  }
}
el("save").onclick = () => {
  try {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([wav(renderVoice(line, takeVoice(), useContour()))], {
        type: "audio/wav",
      }),
    );
    link.download = "voxel.wav";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  } catch (e) {
    el("info").textContent = e.message;
  }
};

selectMode(spoken);
new ResizeObserver(draw).observe(canvas);
