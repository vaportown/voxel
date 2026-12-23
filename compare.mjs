function voices(experiment) {
  if (![undefined, "", "delivery", "clarity", "student", "contacts"].includes(experiment))
    throw Error("Unknown comparison experiment.");
  return experiment === "contacts" ? ["baseline", "contacts"] : ["kokoro", "voxel"];
}

// Only embedded WAVs can reach the audio player. An empty template is valid.
export function readTrials(json, experiment) {
  const rows = JSON.parse(json);
  const keys = voices(experiment);
  const wav = /^data:audio\/wav;base64,[A-Za-z0-9+/]+={0,2}$/;
  if (!Array.isArray(rows) || !rows.every((r) =>
    typeof r?.text === "string" && words(r.text).length &&
    keys.every((k) => typeof r[k] === "string" && wav.test(r[k]))
  )) throw Error("Expected a sentence and two embedded WAVs per pair.");
  return rows;
}

// Randomize prompt order and A assignments independently. Odd rounds give
// either voice an equal chance to supply the extra first listen.
export function balance(count, seed, experiment) {
  if (!Number.isSafeInteger(count) || count < 1)
    throw Error("Expected at least one pair.");
  if (!Number.isInteger(seed) || seed < 1 || seed >= 2147483647)
    throw Error("Invalid round seed.");
  let state = seed;
  function random() {
    state = (state * 48271) % 2147483647;
    return state / 2147483647;
  }
  function shuffle(values) {
    for (let i = values.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [values[i], values[j]] = [values[j], values[i]];
    }
    return values;
  }
  const first = random() < 0.5 ? 0 : 1;
  const keys = voices(experiment);
  const indices = Array.from({ length: count }, (_, i) => i);
  const sides = shuffle(indices.map((i) => (i + first) % 2));
  return shuffle(indices).map((index, i) => ({
    index,
    A: keys[sides[i]],
    B: keys[1 - sides[i]],
  }));
}

function words(text) {
  return text.toLowerCase().replaceAll("’", "'").match(/[a-z0-9]+(?:'[a-z0-9]+)*/g) ?? [];
}

function transcription(text, typed) {
  const heard = words(typed);
  if (!heard.length) return null;
  const ref = words(text);
  let row = Array.from({ length: heard.length + 1 }, (_, j) => j);
  for (const [i, word] of ref.entries()) {
    const next = [i + 1];
    for (const [j, guess] of heard.entries())
      next.push(Math.min(next[j] + 1, row[j + 1] + 1, row[j] + +(word !== guess)));
    row = next;
  }
  return { words: ref.length, edits: row.at(-1) };
}

// Rebuild the export from fixed fields. No clip, reference text, typed
// answer, device detail, or timestamp is copied into the download.
export function score(prompts, order, responses, experiment) {
  if (!prompts.length || prompts.length !== order.length || order.length !== responses.length)
    throw Error("Complete every pair before scoring.");
  const seen = new Set();
  const [left, right] = voices(experiment);
  const totals = { [left]: 0, [right]: 0, tie: 0 };
  const empty = () => ({ sentences: 0, words: 0, edits: 0 });
  const transcripts = { [left]: empty(), [right]: empty() };
  const pairs = order.map(({ index, A, B }, i) => {
    if (
      !Number.isInteger(index) || index < 0 || index >= prompts.length ||
      seen.has(index) || A === B ||
      ![A, B].every((voice) => voice === left || voice === right)
    ) throw Error("Invalid voice assignment.");
    seen.add(index);
    const { choice, plays, transcript = "" } = responses[i] ?? {};
    if (
      !["A", "B", "tie"].includes(choice) ||
      typeof transcript !== "string" || transcript.length > 500 ||
      ![plays?.A, plays?.B].every((n) => Number.isSafeInteger(n) && n >= 1)
    ) throw Error("Expected both listens and one preference.");
    const preferred = choice === "A" ? A : choice === "B" ? B : "tie";
    totals[preferred]++;
    const firstListen = transcription(prompts[index].text, transcript);
    if (firstListen) {
      transcripts[A].sentences++;
      transcripts[A].words += firstListen.words;
      transcripts[A].edits += firstListen.edits;
    }
    return {
      index, A, B, choice, preferred,
      plays: { A: plays.A, B: plays.B },
      firstListen,
    };
  });
  const report = { version: 1, totals, transcripts, pairs };
  if (experiment) report.experiment = experiment;
  return report;
}

export function init() {
  const el = (id) => document.getElementById(id);
  const experiment = document.querySelector('meta[name="experiment"]').content;
  const [left, right] = voices(experiment);
  let rows;
  try {
    rows = readTrials(el("trials").textContent, experiment);
  } catch {
    el("status").textContent = "The embedded comparison data is invalid.";
    return;
  }
  if (!rows.length) return;
  el("empty").hidden = true;
  el("restart").hidden = false;
  const names = {
    kokoro: "Kokoro", voxel: "Voxel", tie: "Ties",
    baseline: "Voxel Classic", contacts: "Voxel Contacts",
  };
  for (const key of [left, "tie", right]) {
    const cell = document.createElement("div");
    const count = document.createElement("output");
    count.id = key === "tie" ? "ties" : key;
    cell.append(names[key], count);
    el("totals").append(cell);
  }
  el("credit").textContent = experiment === "contacts"
    ? "Voxel generated both takes. Contacts uses extra features for consonant transitions."
    : "Kokoro-82M generated the reference clips with the bf_emma voice.";
  const input = el("transcript");
  let order, responses, plays, locked, active, report;

  function stop() {
    if (!active) return;
    active.audio.onended = active.audio.onerror = null;
    active.audio.pause();
    active.button.removeAttribute("data-playing");
    active = null;
  }

  function controls() {
    for (const side of ["A", "B"]) {
      const button = el("play" + side);
      button.disabled = !!active || (side === "B" && !plays.A);
      button.textContent = active?.button === button
        ? "Playing " + side + "…"
        : (plays[side] ? "▶ Replay " : "▶ Play ") + side;
    }
    input.readOnly = locked !== null;
    el("hint").textContent = input.readOnly
      ? "The answer for A is locked. Replay either clip to compare."
      : "Type only the words you heard. Playing B locks this answer.";
    for (const id of ["preferA", "tie", "preferB"])
      el(id).disabled = !!active || !plays.A || !plays.B;
  }

  function play(trial, side, button, review = false) {
    stop();
    const audio = new Audio(rows[trial.index][trial[side]]);
    active = { audio, button };
    button.dataset.playing = "";
    el("status").textContent = "";
    if (!review) {
      if (side === "B") locked ??= input.value.trim();
      controls();
    }
    function finish(ok) {
      if (active?.audio !== audio) return;
      stop();
      if (!ok) el("status").textContent = "Playback failed. Try the clip again.";
      if (review) return;
      if (ok) plays[side]++;
      else if (side === "B" && !plays.B) locked = null;
      controls();
    }
    audio.onended = () => finish(true);
    audio.onerror = () => finish(false);
    audio.play().catch(() => finish(false));
  }

  function showPair() {
    plays = { A: 0, B: 0 };
    locked = null;
    input.value = "";
    el("meter").max = order.length;
    el("meter").value = responses.length;
    el("progress").textContent = "Pair " + (responses.length + 1) + " of " + order.length;
    el("status").textContent = "";
    controls();
    if (responses.length) el("playA").focus();
  }

  function restart() {
    stop();
    order = balance(rows.length, 1 + Math.floor(Math.random() * 2147483646), experiment);
    responses = [];
    report = null;
    for (const id of [left, right, "ties", "edits"])
      el(id).textContent = "";
    el("breakdown").replaceChildren();
    el("round").hidden = false;
    el("results").hidden = true;
    showPair();
  }

  function reveal() {
    report = score(rows, order, responses, experiment);
    input.value = "";
    el("round").hidden = true;
    el("results").hidden = false;
    el("progress").textContent = "Round complete";
    for (const key of [left, right]) el(key).textContent = report.totals[key];
    el("ties").textContent = report.totals.tie;
    const edits = Object.entries(report.transcripts)
      .filter(([, s]) => s.sentences)
      .map(([voice, s]) => names[voice] + " " + s.edits + " / " + s.words);
    el("edits").textContent = edits.length
      ? "Word edits / reference words in your answers for A · " + edits.join(" · ")
      : "You skipped transcription.";
    for (const [i, pair] of report.pairs.entries()) {
      const item = document.createElement("li");
      item.textContent = rows[pair.index].text;
      const answer = document.createElement("p");
      answer.textContent = pair.choice === "tie" ? "Tie" : "Preferred " + names[pair.preferred];
      if (pair.firstListen)
        answer.textContent += " · You heard in A “" + responses[i].transcript + "”";
      const buttons = document.createElement("div");
      buttons.className = "two";
      for (const side of ["A", "B"]) {
        const button = document.createElement("button");
        button.textContent = "▶ " + side + " · " + names[pair[side]];
        button.onclick = () => play(pair, side, button, true);
        buttons.append(button);
      }
      item.append(answer, buttons);
      el("breakdown").append(item);
    }
    el("score").focus();
  }

  for (const side of ["A", "B"]) {
    const button = el("play" + side);
    button.onclick = () => play(order[responses.length], side, button);
  }
  for (const choice of ["A", "tie", "B"]) {
    el(choice === "tie" ? "tie" : "prefer" + choice).onclick = () => {
      responses.push({ choice, plays, transcript: locked });
      if (responses.length === order.length) reveal();
      else showPair();
    };
  }
  el("export").onclick = () => {
    const data = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(data);
    link.download = "voice-comparison.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  };
  el("restart").onclick = restart;
  restart();
}

if (typeof document !== "undefined") init();
