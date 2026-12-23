import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { parseDictionary } from "../english.mjs";
import { speech } from "../speech.mjs";
import { plan } from "../plan.mjs";
import { renderer } from "./shape-render.mjs";
import { prepareStop, renderStop } from "./stop-wave.mjs";
import { basis, curve, limits, onsets, width } from "./feedback.mjs";

export function examples() {
  const data = JSON.parse(readFileSync(new URL("feedback-train.json",import.meta.url)));
  if (data.length !== 16) throw Error("Expected 16 stop quartets");
  return data.flatMap(({ frame, words }, i) =>
    [frame, "Now we say _.", "Who heard _ here?"].map(carrier => {
      const labels = words.map(w => carrier.replace("_",w));
      return { split: i < 12 ? "train" : "development", word: words[0], labels };
    }));
}

function render(work, part) {
  if (!Number.isInteger(part) || part < 0 || part >= 4) throw Error("Unknown render shard");
  const dictionary = parseDictionary(readFileSync(join(work,"cmudict.dict"),"utf8"));
  const voice = renderer(work);
  const rows = examples();
  for (let i=part; i<rows.length; i+=4) {
    const row = rows[i];
    const { line, guesses } = speech(row.labels[0],{ dictionary });
    const selected = onsets(plan(line));
    if (guesses.length || selected.length !== 1) throw Error("Expected one known /p/ transition");
    const pcm = voice("sm2",line), patch = prepareStop(pcm,selected[0]);
    const file = suffix => join(work,"feedback-"+i+suffix);
    const put = (suffix, x) => writeFileSync(file(suffix),Buffer.from(x.buffer,x.byteOffset,x.byteLength));
    put(".f32",pcm);
    put(".f64",basis(patch));
    writeFileSync(file(".json"),JSON.stringify({ ...row, limits, start: patch.start, end: patch.end }));
    if (!i) {
      const verify = limits.map((cap,k) => Array.from({length:width},(_,j) => cap*((j+k)%3-1)));
      const out = pcm.slice();
      renderStop(pcm,out,patch,curve(verify,1));
      put("-probe.f32",out);
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  render(process.argv[2],Number(process.argv[3]));
