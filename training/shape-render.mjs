// Experimental extension to the locked renderer. Separate one factor at a
// time, sharing models, score, duration, correction, and oscillator with m4.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { weights, interpolate } from "./shape-weights.mjs";
import { edges, focus } from "./shape-edge.mjs";
import { cues, emphasize } from "./shape-cues.mjs";
import { predictor } from "../contour.mjs";
import { main, renderer as lab } from "./lab-render.mjs";
import { renderer as phase } from "./phase-render.mjs";
import { shapeSource } from "./lab-source.mjs";
import { predictWide } from "./phase-wide.mjs";
import { contrast, details } from "./phase-detail.mjs";
import { filtered, filters } from "./phase-filter.mjs";
import { accents, accent, ranges } from "./shape-accent.mjs";
import { clarity, enhance } from "./shape-contrast.mjs";
import { localize } from "./shape-region.mjs";
import { controls, controlled } from "./shape-scale.mjs";
import { synthesize, sources, voicing } from "./shape-source.mjs";
import { smooth, correctBroad } from "./phone-broad.mjs";
import { boundary, applyBoundary } from "./word-boundary.mjs";
import { vowels, restoreVowels } from "./word-vowels.mjs";
import { dispersion, selective } from "./dispersion.mjs";
import { nuclei, wordEdges } from "./nuclei.mjs";
import { applyField, field, validateField } from "./field.mjs";
import { applyFeedback, feedback, validate as validateFeedback } from "./feedback.mjs";
import { applyVot, events, later, validate as validateVot, vot } from "./vot.mjs";
import { applyWave, stops, validateWave, wave } from "./stop-wave.mjs";
import { applyLabial, labial, transitions, validateLabial } from "./labial.mjs";
import { distinguish, place } from "./place.mjs";
import { jets } from "./jet.mjs";
import { bars } from "./bar.mjs";
import { cycle } from "./cycle-power.mjs";
import { flow, excite } from "./flow.mjs";
import { guidance, guide } from "./phone-guide.mjs";
import { predictRecurrent } from "./phase-gru.mjs";
import { predictDilated } from "./phase-conv.mjs";

const sequence = {
  q0: { net: "recurrent" }, q1: { net: "dilated" },
  q2: { net: "recurrent", detail: "y2" }, q3: { net: "dilated", detail: "y2" },
  q4: { net: "recurrent", amount: 1.7 }, q5: { net: "dilated", amount: 1.7 },
};
const strength = {
  j0: { amount: 1.5 }, j1: { amount: 2 }, j2: { amount: 2.5 },
  j3: { amount: 1.5, detail: "y2" }, j4: { amount: 2, detail: "y2" },
  j5: { amount: 1.5, gain: 1.4 }, j6: { amount: 1.5, gain: 0.7 },
};

const refine = {
  u0: { net: "dynamic" }, u1: { net: "dynamic", detail: "y2" },
  u2: { net: "dynamic", amount: 1.5 }, u3: { net: "dynamic", amount: 2 },
  u4: { net: "dynamic", raw: true }, u5: { net: "dynamic", detail: "y6" },
};
// Combinations were chosen from the first half of the retired panel.
// Keep the second half separate until the shortlist is frozen.
const combine = {
  k0: { ...refine.u2, pitch: "x3" },
  k1: { ...refine.u2, pitch: "x4" },
  k2: { ...refine.u2, pitch: "x3", detail: "y6" },
  k3: { ...refine.u2, pitch: "x3", gain: .7 },
  k4: { ...refine.u2, pitch: "x3", split: "z5" },
  k5: { ...refine.u2, pitch: "x3", detail: "y5" },
};
const localized = {
  l0: { ...refine.u2, pitch: "x3", region: "vowel" },
  l1: { ...refine.u2, pitch: "x3", region: "edge" },
  l2: { ...refine.u2, pitch: "x3", region: "vowel", detail: "y5" },
  l3: { ...refine.u2, pitch: "x3", region: "edge", detail: "y5" },
  l4: { ...refine.u2, pitch: "x4", region: "vowel", detail: "y6" },
  l5: { ...refine.u2, pitch: "x4", region: "edge", detail: "y6" },
};
// After locking the finalists, compare the next loss on retired data only.
const broad = {
  o0: { net: "broad-net" },
  o1: { ...combine.k0, net: "broad-net" },
  o2: { ...combine.k4, net: "broad-net" },
  o3: { ...combine.k4, net: "broad-net", raw: true },
};
const diction = {
  ...boundary, ...vowels,
  wv0: { ...boundary.wb2, ...vowels.vv0 },
  wv1: { ...boundary.wb2, ...vowels.vv2 },
};
export const families = { field, feedback, later, vot, wave, labial, place, jets, dispersion: { ...selective, ...dispersion }, bars, cycle, flow, diction, guide: { ...guidance, ...smooth }, voicing, ranges, weights, edges, cues, accents, clarity, sequence, strength, refine, split: sources, combine, localized, broad };
const settings = Object.assign({}, ...Object.values(families));
for (const grid of [weights, edges, cues])
  for (const key of Object.keys(grid)) settings[key] = combine.k4;
for (const key of Object.keys(ranges)) settings[key] = { ...combine.k4, pitch: key };
for (const [id, patch] of Object.entries({ ...voicing, ...families.guide })) settings[id] = { ...combine.k4, ...patch };
settings.st0 = { ...settings.sm2, scaleMode: controls.t0 };
// The joint condition changes the two excitation paths on the same clock.
settings.fx0 = settings.st0;
for (const id of Object.keys({ ...place, ...labial, ...wave, ...vot, ...later, ...feedback, ...field, ...nuclei })) settings[id] = settings.sm2;
for (const id of Object.keys({ ...diction, ...flow, ...cycle, ...bars, ...jets, ...families.dispersion })) settings[id] = settings.st0;
settings.rt0 = { ...settings.rp2, scaleMode: controls.t0 };
settings.kt0 = { ...combine.k4, scaleMode: controls.t0 };
settings.kt4 = { ...combine.k4, scaleMode: controls.t4 };
const shortlist = JSON.parse(readFileSync(new URL("shape-shortlist.json", import.meta.url)));
families.duel = Object.fromEntries(Object.entries(shortlist.best).map(([lane, id]) => {
  if (!Object.hasOwn(families[lane], id)) throw Error("Unknown finalist in " + lane);
  return [id, settings[id]];
}));

export function renderer(work) {
  const load = name => JSON.parse(readFileSync(join(work, name + ".json")));
  const prior = predictor(load("prior/w12"));
  const model = load("out/source"), d2 = load("out/sources").d2;
  const nets = { wide: predictWide(load("out/context-net")) };
  const build = { recurrent: predictRecurrent, dilated: predictDilated, dynamic: predictWide, "broad-net": predictWide };
  let phoneMap, vowelMap, labialModel, waveModel, votModel, feedbackModel, fieldModel;
  const original = phase(work);
  const candidate = lab(work, (name, source, inputs, baseline, line) => {
    const { net = "wide", gain = 1, amount = 1, detail, raw, pitch = name, split = name, region, scaleMode, unvoiced } = settings[name] ?? {};
    const predict = Object.hasOwn(weights, name)
      ? nets[name] ??= predictWide(interpolate(load("out/context-net"), load("out/dynamic"), weights[name]))
      : nets[net] ??= build[net](load("out/" + net));
    const prediction = predict(inputs, inputs.map(prior), gain);
    shapeSource(source, prediction, inputs, model, { ...d2, amount });
    if (Object.hasOwn(accents, pitch)) accent(source, inputs, prediction, accents[pitch]);
    if (Object.hasOwn(ranges, pitch)) accent(source, inputs, prediction, ranges[pitch]);
    const change = clarity[detail ?? name];
    let rows = raw ? prediction : change ? enhance(inputs, prediction, change)
      : contrast(inputs, prediction, details.m4);
    if (Object.hasOwn(guidance, name)) {
      phoneMap ??= JSON.parse(readFileSync(new URL("phone-map.json", import.meta.url)));
      rows = guide(inputs, rows, phoneMap, guidance[name]);
    }
    const changeWord = diction[name];
    const periodicity = name === "fx0" ? cycle.cy0 : cycle[name] ?? selective[name]?.mix;
    const carrier = name === "fx0" ? flow.ft2 : flow[name];
    const bar = bars[name], jet = jets[name], phaseShift = dispersion[name];
    const excitation = carrier && (state => excite(state, carrier));
    const broad = name === "st0" || changeWord || excitation || periodicity || bar || jet || phaseShift || place[name] || labial[name] || wave[name] || vot[name] || later[name] || feedback[name] || field[name] || nuclei[name] ? smooth.sm2 : smooth[name];
    if (broad) {
      const predictBroad = nets.broad ??= predictWide(load("out/broad-net"));
      const secondary = predictBroad(inputs, inputs.map(prior), 1);
      shapeSource(source, secondary, inputs, model, { ...d2, amount });
      rows = correctBroad(rows, contrast(inputs, secondary, details.m4), inputs, broad);
      if (labial[name]) {
        labialModel ??= validateLabial(JSON.parse(readFileSync(new URL("labial-model.json", import.meta.url))));
        rows = applyLabial(transitions(source.score), rows, labialModel, labial[name]);
      }
      if (place[name] || nuclei[name]?.lexical) {
        // Recompute both spectra without touching the oscillator or pitch.
        const alternate = features => {
          const base = features.map(prior);
          const spectrum = net => {
            const output = net(features, base, 1);
            shapeSource(null, output, features, model, { ...d2, mix: 0, amount });
            return contrast(features, output, details.m4);
          };
          return correctBroad(spectrum(predict), spectrum(predictBroad), features, broad);
        };
        rows = place[name] ? distinguish(line, source.score, rows, place[name], alternate)
          : wordEdges(source.score, inputs, rows, alternate);
      }
    }
    if (changeWord?.gain || changeWord?.extra) {
      vowelMap ??= JSON.parse(readFileSync(new URL("word-vowels.json", import.meta.url)));
      rows = restoreVowels(inputs, rows, vowelMap, changeWord);
    }
    if (changeWord?.onset || changeWord?.release)
      rows = applyBoundary(source.score.phones, inputs, rows, changeWord);
    if (Object.hasOwn(edges, name)) {
      const backup = nets.wide(inputs, inputs.map(prior), 1);
      shapeSource(source, backup, inputs, model, d2);
      const restored = edges[name].backup === "m4" ? contrast(inputs, backup, details.m4) : backup;
      focus(source.score.phones, inputs, rows, restored, edges[name]);
    }
    if (Object.hasOwn(cues, name)) emphasize(source.score.phones, inputs, rows, cues[name]);
    if (region) localize(source.score.phones, inputs, prediction, rows, region);
    if (Object.hasOwn(controls, name)) return controlled(source, inputs, rows, controls[name]);
    if (Object.hasOwn(sources, split)) {
      const pcm = synthesize(source, inputs, rows, { ...sources[split], continuous: nuclei[name]?.continuous, scaleMode, unvoiced, excitation, periodicity, bar, jet, phaseShift });
      if (field[name] || nuclei[name]) {
        fieldModel ??= validateField(JSON.parse(readFileSync(new URL("field-model.json", import.meta.url))));
        return applyField(pcm, source.score, fieldModel, field[name] ?? field.fd1);
      }
      if (feedback[name]) {
        feedbackModel ??= validateFeedback(JSON.parse(readFileSync(new URL("feedback-model.json", import.meta.url))));
        return applyFeedback(pcm, source.score, feedbackModel, feedback[name]);
      }
      if (Object.hasOwn(later, name)) {
        const onsets = events(source.score).filter(e => e.stop === "p");
        return applyVot(pcm, onsets, { p: { advance: later[name], delay: 0 } }, vot.vt0);
      }
      if (vot[name]) {
        votModel ??= validateVot(JSON.parse(readFileSync(new URL("vot-model.json", import.meta.url))));
        return applyVot(pcm, events(source.score), votModel, vot[name]);
      }
      if (!wave[name]) return pcm;
      waveModel ??= validateWave(JSON.parse(readFileSync(new URL("stop-wave-model.json", import.meta.url))));
      return applyWave(pcm, stops(source.score), waveModel, wave[name]);
    }
    return filtered(source, inputs, rows, filters.f2);
  });
  return (name, line, voice) => {
    const selected = Object.hasOwn(controls, name) || Object.hasOwn(settings, name) || name === "sham";
    return (selected ? candidate : original)(name, line, voice);
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "grid") console.log(JSON.stringify(families));
  else main(...process.argv.slice(2), renderer);
}
