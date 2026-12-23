import type { SingingLine } from "./plan.mjs";

export type AlbumNote = readonly [
  start: number,
  duration: number,
  soprano: number,
  alto: number,
  tenor: number,
  bass: number,
  ipa: string,
  syllable?: string,
];
export interface AlbumPhrase {
  start?: number;
  end?: number;
  section?: string;
  words?: string;
  verse?: number;
  level?: number;
  notes: readonly AlbumNote[];
  entries?: readonly (number | null)[];
}
export interface Album {
  title?: string;
  key?: string;
  credit?: string;
  rate?: number;
  duration?: number;
  phrases: readonly AlbumPhrase[];
}
export interface AlbumPart {
  part: 0 | 1 | 2 | 3;
  name: "soprano" | "alto" | "tenor" | "bass";
  line: SingingLine;
  lead: number;
}
export type Parts = [AlbumPart, AlbumPart, AlbumPart, AlbumPart];

export function fromAlbum(album: Album, options?: { lead?: number }): Parts;
export function fromAlbum(album: Album, part: number): SingingLine;
