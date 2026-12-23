import english from "./english-singing.mjs";
import { createSingingRenderer } from "./singing-engine.mjs";

export const renderSinging = createSingingRenderer(english);
export { parseScore } from "./score.mjs";
export { fromAlbum } from "./album.mjs";
