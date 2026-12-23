import { result, stimulus, trials } from "./contrasts.mjs";
import { rate } from "./singer.mjs";
import { renderVoice } from "./voice.mjs";

const el = (id) => document.getElementById(id);
const buttons = [el("left"), el("right")];
const rounds = [];
let context, source, settings, items, responses, buffer, replays;

function showPair() {
  const i = responses.length;
  buffer = null;
  replays = 0;
  el("progress").textContent = "Pair " + (i + 1) + " of " + items.length;
  el("meter").value = i;
  buttons.forEach((button, j) => {
    button.textContent = items[i].choices[j][0];
    button.disabled = true;
  });
}

function prepare() {
  const mode = el("mode").value;
  const singing = mode === "singing";
  el("pitchLabel").hidden = !singing;
  el("filter").querySelector('[value="sung"]').disabled = !singing;
  if (!singing && el("filter").value === "sung") el("filter").value = "speech";
  const seed = el("seed").value;
  const valid = /^[1-9][0-9]{0,5}$/.test(seed);
  el("seed").setAttribute("aria-invalid", String(!valid));
  el("status").textContent = valid ? "" : "Enter a seed from 1 to 999999.";
  el("play").disabled = !valid;
  settings = {
    mode,
    filter: el("filter").value,
    pitch: singing ? Number(el("pitch").value) : null,
    set: el("set").value,
    seed: Number(seed),
  };
  el("hint").textContent =
    (settings.set === "core"
      ? "Listen for English words."
      : "Compare isolated IPA sounds, including taps and nasalized vowels.") +
    " Keep the seed to repeat the same choices in the same order.";
  items = valid ? trials(settings.set, settings.seed) : [];
  responses = [];
  el("meter").value = 0;
  if (valid) showPair();
  else {
    el("progress").textContent = "";
    for (const button of buttons) button.textContent = "";
  }
}

function restart() {
  if (source) {
    source.onended = null;
    source.stop();
    source.disconnect();
    source = null;
  }
  el("settings").disabled = false;
  el("results").hidden = true;
  el("review").open = false;
  el("breakdown").replaceChildren();
  el("round").hidden = false;
  el("play").textContent = "▶ Play";
  prepare();
}

async function play() {
  const trial = items[responses.length];
  el("settings").disabled = true;
  el("play").disabled = true;
  el("play").textContent = "Playing…";
  el("status").textContent = "";
  for (const button of buttons) button.disabled = true;
  try {
    context ??= new AudioContext();
    await context.resume();
    // Restart may have replaced this round while the audio device opened.
    if (items[responses.length] !== trial) return;
    const replay = !!buffer;
    if (!buffer) {
      const ipa = trial.choices[trial.target][1];
      const pcm = renderVoice(...stimulus(ipa, settings));
      const clip = context.createBuffer(1, pcm.length, rate);
      clip.copyToChannel(pcm, 0);
      buffer = clip;
    }
    const node = context.createBufferSource();
    node.buffer = buffer;
    node.connect(context.destination);
    node.onended = () => {
      node.disconnect();
      if (source !== node) return;
      source = null;
      if (replay) replays++;
      for (const button of buttons) button.disabled = false;
      el("play").disabled = false;
      el("play").textContent = "▶ Replay";
    };
    node.start();
    source = node;
  } catch {
    if (items[responses.length] !== trial) return;
    el("status").textContent = "Audio unavailable. Try again or restart.";
    el("play").textContent = "▶ Play";
    el("play").disabled = false;
  }
}

function describe(round) {
  const voice =
    round.mode === "speech"
      ? "Speech"
      : "Singing on " + (round.pitch === 60 ? "C4" : "G4");
  const filters = { dry: "Dry", speech: "Speech model", sung: "Singing model" };
  return voice + " · " + filters[round.filter];
}

function finish() {
  const report = result(settings, responses);
  const prior = rounds.findLast(
    (r) => r.set === report.set && r.seed === report.seed,
  );
  rounds.push(report);
  el("round").hidden = true;
  el("results").hidden = false;
  el("score").textContent = report.correct + " of " + items.length + " correct";
  el("summary").textContent = [
    describe(report),
    el("set").selectedOptions[0].textContent,
    "Seed " + report.seed,
  ].join(" · ");
  el("comparison").hidden = !prior;
  if (prior) {
    const gained = report.answers.filter(
      (a, i) => a.correct && !prior.answers[i].correct,
    ).length;
    const lost = prior.correct + gained - report.correct;
    el("comparison").textContent = "Previous round on this seed and set · " +
      describe(prior) + " · " + prior.correct + " correct. You gained " +
      gained + " and lost " + lost + ".";
  }
  for (const [i, answer] of report.answers.entries()) {
    const row = el("breakdown").insertRow();
    row.insertCell().textContent = answer.contrast;
    for (const index of [answer.target, answer.choice]) {
      const [label, ipa] = answer.choices[index];
      const cell = row.insertCell();
      cell.textContent = label;
      if (report.set === "core") {
        const sound = document.createElement("span");
        sound.textContent = "/" + ipa + "/";
        cell.append(sound);
      }
    }
    const outcome = row.insertCell();
    outcome.textContent = answer.correct ? "Hit" : "Miss";
    if (prior && answer.correct !== prior.answers[i].correct) {
      const change = document.createElement("span");
      change.textContent = answer.correct ? "was a miss" : "was a hit";
      outcome.append(change);
    }
  }
  el("score").focus();
}

buttons.forEach((button, choice) => {
  button.onclick = () => {
    responses.push({ choice, replays });
    if (responses.length === items.length) return finish();
    showPair();
    play();
  };
});
el("export").onclick = () => {
  const data = JSON.stringify({ version: 1, rounds }, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data], { type: "application/json" }));
  link.download = "voxel-listening.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};
el("settings").oninput = prepare;
function shuffle() {
  const current = Number(el("seed").value);
  const seed = Math.floor(Math.random() * 999999) + 1;
  el("seed").value = current === seed ? (seed % 999999) + 1 : seed;
  prepare();
}
el("shuffle").onclick = shuffle;
el("restart").onclick = restart;
el("play").onclick = play;
shuffle();
