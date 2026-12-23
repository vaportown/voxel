export type Accent = "default" | "us" | "gb";
export type Curve = readonly (readonly [syllable: number, value: number])[];
export interface Voice {
  lead?: number;
  seed?: number;
  articulation?: number;
  detail?: number;
  resonance?: number;
  breath?: number;
  effort?: number;
  roughness?: number;
  vibrato?: number;
  pace?: number;
  scale?: number;
  glide?: number;
  curves?: Partial<Record<"breath" | "effort" | "roughness" | "scale", Curve>>;
}

export interface Gesture {
  onset: number;
  coda: number;
  pitch: readonly [number, number, number];
  gain: number;
}
export type Rest = [midi: null, seconds: number, ipa: ""];
export type SungNote = [midi: number, seconds: number, ipa: string];
export type SpokenNote = [...SungNote, gesture: Gesture];
export type SingingLine = (SungNote | Rest)[];
export type SpeechLine = (SpokenNote | Rest)[];
export type SingingInput = readonly Readonly<SungNote | Rest>[];
export type SpeechInput = readonly Readonly<SpokenNote | Rest>[];
export type Line = SingingInput | SpeechInput;

export const vowel: Record<string, number[]>;
export const consonant: string;
export const diphthongs: readonly string[];
export const syllabics: readonly string[];
export function consonantDuration(c: string): number;
export interface Syllable {
  onset: string[];
  nucleus: string;
  coda: string[];
  nasal?: boolean;
}
export function syllable(text: string): Syllable;

export interface Group extends Syllable {
  begin: number;
  start: number;
  end: number;
  finish: number;
  final: number;
  pre: number;
  attack: boolean;
  release: boolean;
  speech?: Gesture;
}
export interface PlannedNote {
  pitch: number;
  start: number;
  end: number;
  hold: boolean;
  group: Group;
  speech?: Gesture;
}
export interface PlannedPhone {
  symbol: string;
  start: number;
  end: number;
  formants: number[];
  voice: number;
  noise: number[] | undefined;
  group: Group;
  nasal: boolean;
  burst: boolean;
  linked: boolean;
  syllabic?: boolean;
  damped?: boolean;
  aspirated?: boolean;
  roundAt?: number;
  releaseHz?: number;
}
export interface Plan {
  notes: PlannedNote[];
  phones: PlannedPhone[];
  seconds: number;
  lead: number;
}
export function plan(line: Line, lead?: number): Plan;

export interface Phone {
  ipa: string;
  startFrame: number;
  endFrame: number;
  start: number;
  end: number;
  burst: boolean;
}
export interface Timeline {
  frames: number;
  duration: number;
  sampleRate: number;
  phones: Phone[];
  sounds: [start: number, end: number, ipa: string][];
  phoneAt(seconds: number): Phone | null;
}
export function timeline(
  line: Line,
  options?: { lead?: number; sampleRate?: number },
): Timeline;
