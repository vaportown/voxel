import type { SingingInput, Voice } from "./plan.mjs";

/** Prepare up to 30 seconds of sung English at 24 kHz, including the lead. */
export function renderStudioSinging(
  line: SingingInput,
  voice?: Voice,
): Float32Array<ArrayBuffer>;
