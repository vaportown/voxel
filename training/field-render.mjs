import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { speech } from "../speech.mjs";
import { plan } from "../plan.mjs";
import { analyze } from "../trajectory.mjs";
import { trainingRows } from "./cycle-fit.mjs";
import { prepare } from "./phones.mjs";
import { alignment } from "./align-contacts.mjs";
import { renderer } from "./shape-render.mjs";
import { caps, inventory, channels, nodes, mix, width, stages } from "./field.mjs";

export function prompts() {
  const more = JSON.parse(readFileSync(new URL("extended.json",import.meta.url)));
  return [...trainingRows(), ...more.slice(0,64).map(r => prepare({ ...r, split: "train" }))];
}

function main(work,part) {
  const rows = prompts();
  const file = name => join(work,name);
  const load = name => JSON.parse(readFileSync(file(name + ".json")));
  if (part === "prepare") return writeFileSync(file("manifest.json"),JSON.stringify(rows));
  if (!/^[0-3]$/.test(part) || JSON.stringify(rows) !== JSON.stringify(load("manifest")))
    throw Error("Unexpected field training split");
  const render = renderer(work);
  for (let i=Number(part); i<rows.length; i+=4) {
    const row = rows[i], {line,guesses} = speech(row.text);
    if (guesses.length || line.length !== row.tokens.length || line.some((n,j) => n[2] !== row.tokens[j].ipa))
      throw Error("Unexpected phone sequence");
    const score = plan(line);
    const bytes = readFileSync(file(i+"-teacher.f32"));
    const teacher = new Float32Array(bytes.buffer,bytes.byteOffset,bytes.length/4);
    const knots = alignment(score,row,load(i+"-alignment"),load(i+"-edges"),analyze(teacher));
    const pcm = render("sm2",line), bands = channels(pcm), points = nodes(score);
    const save = (name,v) => writeFileSync(file(i+"-"+name+".f32"),v);
    save("source",pcm);
    save("channels",bands);
    writeFileSync(file(i+"-field.json"),JSON.stringify({ text:row.text, inventory, caps, points, knots }));
    if (!i) {
      const probe = Array.from({length:inventory.length*stages.length},(_,k) =>
        Array.from({length:width},(_,j) => (k+j)%7-3));
      save("probe",mix(pcm,bands,points,probe,1));
    }
  }
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  main(...process.argv.slice(2));
