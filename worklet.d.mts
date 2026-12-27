import type { VoicePack } from "./packs.mjs";
import type { Line, Phone, Timeline, Voice } from "./plan.mjs";
import type { SpeechPreset } from "./speech-runtime.mjs";
import type { SingingPreset } from "./singing.mjs";
export type { Line, Phone, Voice } from "./plan.mjs";

export interface VoxelOptions {
  pack?: VoicePack;
  workers?: number;
  processorURL?: string | URL;
  workerURL?: string | URL;
}
export interface PrepareOptions {
  pack?: VoicePack;
  preset?: "physical" | "studio" | SpeechPreset | SingingPreset;
  voice?: Voice;
  lead?: number;
  signal?: AbortSignal;
}
export interface Take extends Timeline {
  readonly node: AudioWorkletNode;
  readonly ended: Promise<void>;
  readonly startTime: number | null;
  start(when?: number): void;
  stop(when?: number): void;
  phoneAt(contextSeconds?: number): Phone | null;
}
export interface Voxel {
  prepare(line: Line, options?: PrepareOptions): Promise<Take>;
  close(): void;
}
export function createVoxel(
  context: BaseAudioContext,
  options?: VoxelOptions,
): Voxel;
