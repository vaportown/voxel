import type { Accent, SpeechInput, SpeechLine, Voice } from "./plan.mjs";
export type { Accent, SpeechInput, SpeechLine, Voice } from "./plan.mjs";

export type SpeechPreset = "sm2" | "fd1";
export type Dictionary = Map<string, string[]>;
export interface SpeechOptions {
  speed?: number;
  pitch?: number;
  expression?: number;
  rhythm?: number;
  accent?: Accent;
  intonation?: "auto" | "rise" | "fall" | "level" | "fall-rise";
  delivery?: "classic" | "pitch" | "timing" | "half" | "full";
  dictionary?: Dictionary | null;
}
export function parseDictionary(text: string): Dictionary;
export function speech(
  text: string,
  options?: SpeechOptions,
): { line: SpeechLine; guesses: string[] };
export function renderSpeech(
  line: SpeechInput,
  voice?: Voice,
  preset?: SpeechPreset,
): Promise<Float32Array<ArrayBuffer>>;
