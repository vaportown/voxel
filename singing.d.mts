import type { Accent, SingingInput, SingingLine, Voice } from "./plan.mjs";
export type { Accent, SingingInput, SingingLine, Voice } from "./plan.mjs";
export { fromAlbum } from "./album.mjs";
export type {
  Album,
  AlbumNote,
  AlbumPhrase,
  AlbumPart,
  Parts,
} from "./album.mjs";

export type SingingPreset = "lowNotch" | "fullDepth";
export function parseScore(
  text: string,
  options?: { accent?: Accent },
): SingingLine;
export function renderSinging(
  line: SingingInput,
  voice?: Voice,
  preset?: SingingPreset,
): Float32Array<ArrayBuffer>;
