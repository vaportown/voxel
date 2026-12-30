import type { Plan } from "./plan.mjs";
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

/** Shape English /p/ once, in place, using the same plan and lead as the 24 kHz speech. */
export function shapeLipReleases(pcm: Float32Array, score: Plan): void;
