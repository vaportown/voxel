import profile from "./profile.mjs";
import sungProfile from "./singing-profile.mjs";
import { Envelope } from "./envelope.mjs";
import { plan, vowel } from "./plan.mjs";
import { Tract, rate } from "./tract.mjs";
export { rate };

const tau = 2 * Math.PI,
  hop = 60;
const mix = (a, b, x) => a + (b - a) * x;
// Approximate the cancellation from the nasal side branch with a notch.
// A closed oral cavity puts the zero higher as the contact moves back.
const nosePole = Math.exp((-tau * 190) / rate);
const noseGain = (1 + nosePole) / 2;
function nasalZero(p) {
  if (!p.nasal) return 0;
  if (p.syllabic)
    return p.symbol === "m" ? 850 : p.symbol === "n" ? 1750 : 2500;
  return p.symbol in vowel ? p.formants[0] + 210 : 0;
}

function ease(x) {
  x = Math.max(0, Math.min(1, x));
  return x * x * (3 - 2 * x);
}
export const presets = {
  lyric: {
    breath: 0.24,
    effort: 0.56,
    roughness: 0,
    vibrato: 27,
    pace: 5.3,
    scale: 1.045,
    glide: 0.08,
  },
  hush: {
    breath: 0.57,
    effort: 0.28,
    roughness: 0,
    vibrato: 14,
    pace: 5,
    scale: 1,
    glide: 0.103,
  },
  bright: {
    breath: 0.12,
    effort: 0.82,
    roughness: 0,
    vibrato: 34,
    pace: 5.65,
    scale: 1.09,
    glide: 0.065,
  },
  low: {
    breath: 0.19,
    effort: 0.54,
    roughness: 0,
    vibrato: 21,
    pace: 4.95,
    scale: 0.9,
    glide: 0.087,
  },
};
const limits = {
  articulation: [0, 1],
  detail: [0, 1],
  resonance: [0, 1],
  breath: [0, 1],
  effort: [0, 1],
  roughness: [0, 1],
  vibrato: [0, 80],
  pace: [3, 8],
  scale: [0.8, 1.16],
  glide: [0.005, 0.2],
};

const controls = ["breath", "effort", "scale", "roughness"];
// An unaligned 720-sample window can touch thirteen control hops.
const historyLength = 720;
const slots = historyLength / hop + 1;
const slot = (frame) => (Math.floor(frame / hop) % slots) * controls.length;

// Alternate strong and weak pulses without changing the glottal clock.
// For a steady control, the two multipliers have unit mean square.
function pulseGain(roughness, parity) {
  const depth = 0.6 * roughness;
  return (1 + parity * depth) / Math.sqrt(1 + depth * depth);
}

function curve(name, points, count) {
  if (!Array.isArray(points) || !points.length || points.length > 10000)
    throw Error("Use 1 to 10,000 points for the " + name + " curve");
  const [low, high] = limits[name];
  const knots = [];
  for (const pair of points) {
    if (!Array.isArray(pair) || pair.length !== 2)
      throw Error("Use [syllable position, value] for each " + name + " point");
    const [position, value] = pair;
    if (
      !Number.isFinite(position) ||
      position < 0 ||
      position > count ||
      (knots.length && position <= knots.at(-1)[0])
    )
      throw Error("Curve positions must increase from 0 through " + count);
    if (!Number.isFinite(value) || value < low || value > high)
      throw Error(`Use ${name} curve values from ${low} to ${high}`);
    knots.push([position, value]);
  }
  let i = 0;
  return (x) => {
    while (i + 1 < knots.length && x >= knots[i + 1][0]) i++;
    const a = knots[i],
      b = knots[i + 1];
    if (!b || x <= a[0]) return a[1];
    return mix(a[1], b[1], (x - a[0]) / (b[0] - a[0]));
  };
}

function voiceCurves(notes, curves) {
  if (
    !curves ||
    typeof curves !== "object" ||
    ![Object.prototype, null].includes(Object.getPrototypeOf(curves))
  )
    throw Error("Expected a voice curves object");
  const keys = Reflect.ownKeys(curves);
  if (!keys.length || keys.some((key) => !controls.includes(key)))
    throw Error("Specify curves for breath, effort, scale, or roughness");
  // A tie extends its group. Use the actual consonant onset and final
  // release so a pickup advances the curve and a gap holds its value.
  const groups = notes.filter((note) => !note.hold).map((note) => note.group);
  const tracks = {};
  for (const key of keys) tracks[key] = curve(key, curves[key], groups.length);
  let i = 0;
  return {
    ...tracks,
    apply(t, v) {
      while (i + 1 < groups.length && t >= groups[i].finish) i++;
      const { begin, finish } = groups[i];
      const x = i + Math.max(0, Math.min(1, (t - begin) / (finish - begin)));
      for (const key of keys) if (this[key]) v[key] = this[key](x);
    },
  };
}

function boundary(left, right) {
  return Math.min(
    0.047,
    0.48 * (left.end - left.start),
    0.48 * (right.end - right.start),
  );
}

function tuneNoise(filter, freq, width) {
  const r = Math.exp((-Math.PI * width) / rate);
  filter.b = 2 * r * Math.cos((tau * freq) / rate);
  filter.c = -r * r;
  filter.a = Math.sqrt(
    (((1 - r * r) * ((1 + r * r) ** 2 - filter.b * filter.b)) / (1 + r * r)) *
      3,
  );
}

function noiseSample(filter, air) {
  const y = filter.a * air + filter.b * filter.n1 + filter.c * filter.n2;
  filter.n2 = filter.n1;
  filter.n1 = y;
  return y;
}

function burstPressure(p, pos, amount) {
  // Release into another constriction, as in /tʃ/, vents less air.
  const peak = p.damped ? 0.26 : 1.18;
  return mix(1, peak * Math.exp(-2 * pos), amount);
}

// Compare seconds as update() does. Multiplication alone can shift a
// boundary by one sample, e.g. 0.0175 * 24000 is slightly above 420.
function firstSample(time) {
  const i = Math.round(time * rate);
  return i / rate < time ? i + 1 : i;
}

// A compressed cluster can fit a whole release between control updates.
// Schedule only those releases at audio rate, on the same clock as read().
function shortBursts(phones) {
  const bursts = [];
  for (const p of phones) {
    if (!p.burst) continue;
    const first = firstSample(p.start);
    const end = firstSample(p.end);
    if (first < end && Math.ceil(first / hop) * hop >= end)
      bursts.push({ p, first, end, a: 0, b: 0, c: 0, n1: 0, n2: 0 });
  }
  return bursts;
}

export class Singer {
  tract = new Tract();
  history = new Float64Array(slots * controls.length);
  position = 0;
  ni = 0;
  pi = 0;
  burstIndex = 0;
  phase = 0;
  flutter = 0;
  variation = 0;
  cycle = 1;
  parity = 1;
  flow = 0;
  lp = 0;
  nose = 0;
  z1 = 0;
  z2 = 0;
  power = 1;
  n1 = 0;
  n2 = 0;
  gain = 0;
  hiss = 0;
  pressure = 1;
  dp = 0;
  dg = 0;
  dh = 0;
  inc = 0;
  df = 0;

  constructor(
    line,
    { lead = 0.2, seed = 1, envelope = null, curves, ...voice } = {},
  ) {
    this.score = plan(line, lead);
    this.bursts = shortBursts(this.score.phones);
    this.spoken = Boolean(this.score.notes[0].speech);
    this.profile = envelope ?? profile;
    if (envelope || voice.detail !== undefined || this.spoken)
      this.envelope = new Envelope(this.profile, this.score.notes);
    this.frames = Math.round(this.score.seconds * rate);
    if (!Number.isSafeInteger(seed)) throw Error("Use an integer seed");
    this.rng = seed | 0;
    this.offset = this.random() * 5;
    this.voice = {
      ...presets.lyric,
      detail: envelope || this.spoken ? 1 : 0,
      resonance: 0,
      articulation: 1,
    };
    this.set(voice);
    this.current = { ...this.voice };
    if (curves !== undefined) {
      this.curves = voiceCurves(this.score.notes, curves);
      this.curves.apply(0, this.current);
    }
    this.pulseGain = pulseGain(this.current.roughness, this.parity);
  }

  set(changes) {
    for (const [name, x] of Object.entries(changes)) {
      if (
        !Object.hasOwn(limits, name) ||
        !Number.isFinite(x) ||
        x < limits[name][0] ||
        x > limits[name][1]
      )
        throw Error("Invalid voice parameter " + name);
    }
    if (changes.detail && !this.envelope)
      this.envelope = new Envelope(this.profile, this.score.notes);
    if (changes.resonance && !this.sung && !this.spoken)
      this.sung = new Envelope(sungProfile, this.score.notes);
    Object.assign(this.voice, changes);
    // Live edits take over only the controls they name. The usual smoothing
    // resumes from the last curve value for the rest of this performance.
    if (this.curves) {
      for (const key of controls)
        if (Object.hasOwn(changes, key)) this.curves[key] = null;
      if (!controls.some((key) => this.curves[key])) this.curves = null;
    }
  }

  // The spectral filter reads ahead. Return the controls at its analysis
  // centre, even if a later hop has already seen a live parameter edit.
  controlsAt(frame) {
    if (
      !Number.isInteger(frame) ||
      frame < 0 ||
      frame >= this.position ||
      this.position - frame > historyLength
    )
      return null;
    const i = slot(frame);
    return {
      breath: this.history[i],
      effort: this.history[i + 1],
      scale: this.history[i + 2],
      roughness: this.history[i + 3],
    };
  }

  random() {
    this.rng = (Math.imul(1664525, this.rng) + 1013904223) | 0;
    return this.rng / 2147483648;
  }

  update(t) {
    const { notes, phones } = this.score,
      v = this.current;
    for (const key in v) v[key] += 0.09 * (this.voice[key] - v[key]);
    this.curves?.apply(t, v);
    const base = slot(this.position);
    for (let k = 0; k < controls.length; k++)
      this.history[base + k] = v[controls[k]];
    while (this.pi + 1 < phones.length && t >= phones[this.pi].end) this.pi++;
    const p = phones[this.pi],
      g = p.group;
    while (this.ni + 1 < notes.length && t >= notes[this.ni].end) this.ni++;
    // If a pickup needs more room than its rest, the planner releases the
    // preceding syllable early. Follow that handoff for detached attacks.
    const pickup = notes[this.ni + 1];
    if (
      !this.spoken &&
      g.attack &&
      t >= g.begin &&
      pickup?.group === g &&
      !pickup.hold
    )
      this.ni++;
    const note = notes[this.ni],
      next = notes[this.ni + 1],
      prev = notes[this.ni - 1];
    let pitch = note.pitch;
    // Glide into a connected note. A detached pickup uses its own pitch.
    if (next && (!next.group.attack || next.hold)) {
      const w = Math.min(
        v.glide * (next.hold ? 1.35 : 1),
        note.end - note.start,
        next.end - next.start,
      );
      pitch = mix(pitch, next.pitch, ease((t - note.end) / w + 0.6));
    }
    if (prev && (!note.group.attack || note.hold)) {
      const w = Math.min(
        v.glide * (note.hold ? 1.35 : 1),
        note.end - note.start,
        prev.end - prev.start,
      );
      if (t < note.start + 0.4 * w)
        pitch = mix(prev.pitch, pitch, ease((t - note.start) / w + 0.6));
    }
    const age = t - g.start,
      left = g.finish - t;
    const time = t + this.offset;
    this.flutter +=
      (tau *
        (v.pace + 0.11 * Math.sin(4.71 * time) + 0.06 * Math.sin(13 * time)) *
        hop) /
      rate;
    const vibrato = note.speech
      ? 0
      : ease((age - 0.16) / 0.23) * ease(left / 0.12) * Math.sin(this.flutter);
    const bend =
      (g.attack ? -0.32 : -0.06) * (1 - ease(age / 0.125)) -
      (g.release ? 0.21 : 0) * (1 - ease(left / 0.13));
    pitch +=
      bend +
      0.01 * v.vibrato * vibrato +
      0.036 * Math.sin(12 * time) +
      0.025 * Math.sin(17 * time);
    if (note.speech) {
      const u = (2 * (t - note.start)) / (note.end - note.start);
      const [a, b, c] = note.speech.pitch;
      pitch = u < 1 ? mix(a, b, ease(u)) : mix(b, c, ease(u - 1));
    }
    const hz = 440 * 2 ** ((pitch - 69) / 12);
    if (!this.inc) this.inc = hz / rate;
    this.df = (hz / rate - this.inc) / hop;

    const before = phones[this.pi - 1],
      after = phones[this.pi + 1];
    let q = p,
      blend = 0;
    if (before && p.start - before.end < 1e-6) {
      const w = boundary(before, p);
      if (t < p.start + w) {
        q = before;
        blend = 0.5 * (1 - ease((t - p.start) / w));
      }
    }
    if (after && after.start - p.end < 1e-6) {
      const w = boundary(p, after);
      if (t > p.end - w) {
        q = after;
        blend = 0.5 * (1 - ease((p.end - t) / w));
      }
    }
    const amount = v.articulation;
    if (q !== p && !(q === before ? before : p).linked) blend *= 1 - amount;
    let voiced = mix(p.voice, q.voice, blend);
    const pos = (t - p.start) / (p.end - p.start);
    const edge = Math.min(pos, 1 - pos);
    // A tap interrupts the oral flow for only a few milliseconds. A
    // glottal stop shuts off the source, including aspirated air.
    if (p.symbol === "ɾ") voiced *= 1 - 0.84 * ease(3 * edge);
    const shut = p.symbol === "ʔ" ? ease(3.5 * edge) : 0;
    voiced *= 1 - shut;
    // Air pressure behind a closed stop reduces the voicing drive.
    if (p.linked && after.burst) voiced *= 1 - amount * 0.83 * ease(pos);
    // Tongue and lip motion extend into the vowel even after a short
    // release. Leave source voicing on the shorter acoustic boundary.
    if (amount && (p.symbol in vowel || p.syllabic)) {
      const entering = pos < 0.5;
      const contact = entering ? before : after;
      if (
        (entering ? before?.linked : p.linked) &&
        !(contact.symbol in vowel || contact.syllabic)
      ) {
        const width = Math.min(0.062, 0.48 * (p.end - p.start));
        const distance = entering ? t - p.start : p.end - t;
        q = contact;
        blend = mix(blend, 0.5 * ease(1 - distance / width), amount);
      }
    }
    const wander =
      1 + 0.007 * Math.sin(time * 6.1) + 0.004 * Math.sin(time * 16.3);
    const scale = v.scale * wander;
    let f1 = mix(p.formants[0], q.formants[0], blend) * scale;
    const f2 = mix(p.formants[1], q.formants[1], blend) * scale;
    const f3 = mix(p.formants[2], q.formants[2], blend) * scale;
    const nasal = mix(+p.nasal, +q.nasal, blend);
    f1 *= 0.94 + 0.11 * v.effort;
    // Open up close vowels in head voice. Avoid pushing F1 onto F2.
    f1 +=
      mix(0.57, 0.91, ease((hz - 360) / 230)) *
      Math.max(0, Math.min(f2 - 120, 1.06 * hz) - f1) *
      (1 - nasal);
    this.tract.tune(f1, f2, f3, scale, v.breath, hop);
    this.envelope?.target(
      this.ni,
      p.symbol in vowel && t >= p.start && t < p.end ? v.detail : 0,
    );

    const active = t >= p.start && t < p.end;
    this.sung?.target(this.ni, active && p.symbol in vowel ? 1 : 0);
    const attack = g.attack
      ? ease(
          (t - g.begin) /
            Math.min(note.speech ? 0.018 : 0.06, (g.finish - g.begin) * 0.3),
        )
      : 1;
    const release = g.release
      ? ease(
          left /
            Math.min(note.speech ? 0.036 : 0.12, (g.finish - g.begin) * 0.26),
        )
      : 1;
    const env = active ? attack * release : 0;
    const duration = g.finish - g.start;
    // Rearticulate adjacent bare vowels without breaking tied notes.
    const onset = !g.attack && !g.pre ? 0.62 + 0.38 * ease(age / 0.052) : 1;
    const shape =
      onset * (0.8 + 0.2 * Math.sin((Math.PI * Math.max(0, age)) / duration));
    const motion =
      1 +
      0.043 * Math.sin(time * 9) +
      0.025 * Math.sin(time * 21) +
      0.046 * vibrato;
    const level =
      0.157 * (0.75 + 0.43 * v.effort) * motion * (note.speech?.gain ?? 1);
    this.level = level;
    // Feed the short breath after an unvoiced release through the tract.
    const aspiration =
      p.symbol === "h"
        ? 1
        : p.aspirated
          ? amount * ease(pos * 4) * ease((1 - pos) * 2)
          : 0;
    const target = level * env * shape * mix(voiced, 0.28, aspiration);
    this.dg = (target - this.gain) / hop;
    this.air = mix(v.breath * (1 - 0.2 * v.breath), 1, aspiration);
    const a = nasalZero(p),
      b = nasalZero(q);
    this.port = mix(+!!a, +!!b, blend);
    this.muffle = nasal - 0.55 * this.port;
    if (this.port) {
      const zero = mix(a || b, b || a, blend) * scale;
      this.zero = (1 + nosePole) * Math.cos((tau * zero) / rate);
    } else this.z1 = this.z2 = 0;
    this.head = ease((hz - 240) / 330);
    this.drive = 1 - shut;
    this.closure = (0.84 - 0.23 * v.effort) * (1 - 0.45 * shut);
    this.slope = 1 - Math.exp((-tau * (470 + 2200 * v.effort)) / rate);
    let hiss = 0,
      pressure = 1;
    if (p.noise && active) {
      const [center, bandwidth, amp] = p.noise;
      let freq = center,
        width = bandwidth;
      const jet = p.burst
        ? Math.exp(-pos * 3)
        : ease(pos * 4) * ease((1 - pos) * 4);
      if (p.burst) {
        freq = mix(center, p.releaseHz ?? center, amount);
        pressure = burstPressure(p, pos, amount);
      } else {
        // Protruding lips lengthen the cavity downstream of the constriction.
        const round =
          p.roundAt === undefined ? 0 : ease(1 + (t - p.roundAt) / 0.115);
        freq *= 1 - amount * (0.18 * round + 0.06 * (1 - jet));
        if ("szʃʒ".includes(p.symbol)) width *= 1 - amount * 0.24 * jet;
      }
      tuneNoise(this, freq, width);
      hiss = level * amp * jet;
    }
    // Keeping the noise gate independent of pressure preserves the random
    // sequence driving glottal jitter while the gesture amount changes.
    this.dp = (pressure - this.pressure) / hop;
    this.dh = (hiss - this.hiss) / hop;
  }

  tick() {
    this.phase += (this.inc += this.df) * this.cycle;
    if (this.phase >= 1) {
      this.phase--;
      this.cycle = 1 + 0.0035 * this.random();
      this.variation = 0.027 * this.random();
      this.parity = -this.parity;
      this.pulseGain = pulseGain(this.current.roughness, this.parity);
    }
    // Rosenberg flow pulse, differentiated for lip radiation. Smooth the
    // closure at the audio rate and modulate aspiration with open area.
    const x = this.phase / this.closure;
    const flow =
      x < 0.67
        ? 0.5 - 0.5 * Math.cos((Math.PI * x) / 0.67)
        : x < 1
          ? Math.cos((0.5 * Math.PI * (x - 0.67)) / 0.33)
          : 0;
    const pulse = ((flow - this.flow) / this.inc) * 0.27 * this.pulseGain;
    this.flow = flow;
    this.lp += this.slope * (pulse - this.lp);
    const air = this.random();
    // Blend a smooth opening cycle into the pulse for head voice.
    const round = Math.sin(tau * (this.phase - 0.04));
    const source = mix(this.lp, round, 0.17 + 0.12 * this.head);
    const src =
      source * (1 + this.variation) * (1 - this.air) +
      air * this.air * (0.17 + 0.46 * flow);
    let oral = this.tract.tick(src * this.drive);
    if (this.port) {
      const filtered = noseGain * oral + this.z1;
      this.z1 = this.z2 + this.zero * (filtered - oral);
      this.z2 = noseGain * oral - nosePole * filtered;
      oral = mix(oral, filtered, 0.8 * this.port);
    }
    this.nose += 0.16 * (oral - this.nose);
    const y = mix(oral, this.nose, this.muffle);
    this.power += 0.0015 * (y * y - this.power);
    this.gain += this.dg;
    this.hiss += this.dh;
    this.pressure += this.dp;
    let noise = 0;
    if (this.hiss > 1e-9) {
      noise = noiseSample(this, this.random());
    } else {
      this.n1 = this.n2 = 0;
    }
    const signal = (this.gain * y) / Math.sqrt(0.015 + this.power);
    const shaped = this.envelope ? this.envelope.apply(signal) : signal;
    const sound = this.sung
      ? mix(shaped, this.sung.apply(signal), this.current.resonance)
      : shaped;
    let output = sound + this.hiss * noise * this.pressure;
    const burst = this.bursts[this.burstIndex];
    if (burst && this.position >= burst.first) {
      const { p, first, end } = burst;
      const [center, width, amp] = p.noise;
      const amount = this.current.articulation;
      if (this.position === first)
        tuneNoise(burst, mix(center, p.releaseHz ?? center, amount), width);
      const pos = (this.position - first) / (end - first);
      const jet = amp * Math.exp(-3 * pos) * burstPressure(p, pos, amount);
      // Reuse this sample's air so the burst cannot shift later jitter.
      output += this.level * jet * noiseSample(burst, air);
      if (this.position + 1 === end) this.burstIndex++;
    }
    // The filter can use a different excitation, but any physical bypass
    // must receive the signal before that substitution.
    this.physical = output;
    if (this.excite) output = this.excite(output, pulse, air, flow);
    return Math.tanh(output);
  }

  // Fill one block. State spans calls, regardless of the host's block size.
  read(out) {
    return this.readPair(out);
  }

  readPair(out, dry) {
    const n = Math.min(out.length, this.frames - this.position);
    for (let i = 0; i < n; i++, this.position++) {
      if (this.position % hop === 0) this.update(this.position / rate);
      out[i] = this.tick();
      if (dry) dry[i] = Math.tanh(this.physical);
    }
    out.fill(0, n);
    if (dry) dry.fill(0, n);
    return n;
  }
}

export function render(line, options) {
  const singer = new Singer(line, options);
  const pcm = new Float32Array(singer.frames);
  singer.read(pcm);
  return pcm;
}
