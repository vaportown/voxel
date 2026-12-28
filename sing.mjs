import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { fromAlbum } from "./album.mjs";
import { parseScore } from "./score.mjs";
import { presets, rate } from "./singer.mjs";
import { renderVoice } from "./voice.mjs";
import { songs } from "./examples.mjs";
import { wav } from "./wav.mjs";

try {
  const { values, positionals } = parseArgs({
    options: {
      contour: { type: "boolean", default: false },
      sung: { type: "boolean", default: false },
      ...Object.fromEntries(
        ["album", "part", "accent", "voice", "out", "set"].map((key) => [
          key,
          { type: "string" },
        ]),
      ),
    },
    allowPositionals: true,
  });
  const {
    album,
    part,
    voice = "lyric",
    out = "voxel.wav",
    set = "{}",
  } = values;
  if (album && values.accent !== undefined)
    throw Error("Album scores supply their own IPA. Omit --accent.");
  if (values.sung && values.contour)
    throw Error("Choose either --sung or --contour");
  if (!Object.hasOwn(presets, voice))
    throw Error("Choose lyric, hush, bright, or low");
  if (
    positionals.length > 1 ||
    (album && positionals.length) ||
    (!album && part !== undefined)
  )
    throw Error("Supply one quoted score or --album score.json --part 0");
  if (part !== undefined && !/^[0-3]$/.test(part))
    throw Error("Choose a part from 0 (soprano) through 3 (bass).");
  const overrides = JSON.parse(set);
  if (!overrides || typeof overrides !== "object" || Array.isArray(overrides))
    throw Error("Use a JSON object after --set");
  const line = album
    ? fromAlbum(JSON.parse(readFileSync(album, "utf8")), Number(part ?? 0))
    : parseScore(positionals[0] ?? songs["Silent night"], {
        accent: values.accent,
      });
  const start = performance.now();
  const pcm = renderVoice(
    line,
    { ...presets[voice], lead: album ? 0 : 0.2, ...overrides },
    values.sung ? "sung" : values.contour,
  );
  const elapsed = (performance.now() - start) / 1000;
  writeFileSync(out, wav(pcm), { flag: "wx" });
  console.log(
    out,
    (pcm.length / rate).toFixed(3) +
      " s, " +
      (pcm.length / rate / elapsed).toFixed(1) +
      "× real time to synthesize",
  );
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
