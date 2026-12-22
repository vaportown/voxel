import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { perform } from "./performance.mjs";

const output = process.argv[2];
const { freeRuns } = JSON.parse(readFileSync(join(output, "sweep.json"), "utf8"));
const metrics = perform(freeRuns[0], output);
console.log(JSON.stringify(metrics));
writeFileSync(join(output, "timing.json"), JSON.stringify(metrics, null, 2) + "\n");
