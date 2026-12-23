import type { SpeechInput, SpeechPreset, Voice } from "./speech-runtime.mjs";
export type {
  SpeechInput,
  SpeechLine,
  SpeechPreset,
  Voice,
} from "./speech-runtime.mjs";

export function renderSpeech(
  line: SpeechInput,
  voice?: Voice,
  preset?: SpeechPreset,
): Float32Array<ArrayBuffer>;
