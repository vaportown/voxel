import type { Voice, SpeechInput, SingingInput } from "./plan.mjs";
import type { SpeechPreset } from "./speech-runtime.mjs";
import type { SingingPreset } from "./singing.mjs";

declare const pack: unique symbol;
export interface VoicePack {
  readonly [pack]: true;
  readonly id: string;
  readonly revision: number;
  readonly language: string;
  readonly modes: readonly ("speech" | "singing")[];
  renderSpeech(
    line: SpeechInput,
    voice?: Voice,
    preset?: SpeechPreset,
  ): Promise<Float32Array<ArrayBuffer>>;
  renderSinging(
    line: SingingInput,
    voice?: Voice,
    preset?: SingingPreset,
  ): Promise<Float32Array<ArrayBuffer>>;
}
export interface EnglishVoice extends VoicePack {
  renderSinging(
    line: SingingInput,
    voice?: Voice,
    preset?: SingingPreset | "studio",
  ): Promise<Float32Array<ArrayBuffer>>;
}
export const english: EnglishVoice;
export interface PackPin {
  readonly id: string;
  readonly revision: number;
  /** DER-encoded SPKI public key from the publisher, pinned by the application. */
  readonly publicKey: Uint8Array | ArrayBuffer;
}
export function loadVoicePack(
  source: Uint8Array | ArrayBuffer | Response,
  pin: PackPin,
): Promise<VoicePack>;
