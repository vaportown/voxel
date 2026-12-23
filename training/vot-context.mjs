// A second, crossed test. No examples in this panel set the timing targets.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { prepare } from "./phones.mjs";
import { symbols, validate } from "./vot.mjs";
import { grid } from "./vot-fit.mjs";

const digest = data => createHash("sha256").update(JSON.stringify(data)).digest("hex");
const read = path => JSON.parse(readFileSync(path));
const mean = xs => xs.length ? xs.reduce((a,b) => a+b,0)/xs.length : null;
const factors = { preceding: ["si", "sid"], suffix: ["nəm", "ləm"], mark: [".", "?"] };

export function panel() {
  const rows = [];
  for (const preceding of factors.preceding) for (const suffix of factors.suffix)
    for (const mark of factors.mark) for (const nucleus of ["i","ɛ","ɑ","u","ʌ"]) for (const stop of symbols) {
      const text = "/wi/ /" + preceding + "/ /ˈ" + stop + nucleus + "." + suffix + "/" + mark;
      rows.push({ ...prepare({ text, split: "validation" }), side: "onset", nucleus, stop, preceding, suffix });
    }
  return rows;
}

// Median detected lags in the original 132 usable training pairs.
// Select the edit using only the candidate measurements at inference.
// Index zero (unchanged) wins ties. A missed detection cannot win.
export const centers = { p:45, t:71, k:61 };
export function adaptive(stop, marks) {
  if (!marks[0]) return 0;
  const costs = grid.map(({ advance, delay }, i) => marks[i]
    ? Math.abs(marks[i].lag-centers[stop]) + .045*Math.abs(advance) + .06*Math.abs(delay)
    : Infinity);
  return costs.indexOf(Math.min(...costs));
}

const variants = ["sm2", "fixed", "adaptive"];
function stats(rows) {
  const common = rows.filter(r => r.target && r.sm2);
  const result = { total: rows.length, matched: common.length };
  for (const k of variants) {
    const errors = common.map(r => r[k] ? Math.min(120,Math.abs(r[k]-r.target)) : 120);
    result[k] = mean(errors);
  }
  return result;
}

// Difference between the second and first level of a factor. Match the
// vowel, stop, and both other factors, excluding incomplete pairs.
export function effects(rows) {
  const keys = Object.keys(factors);
  const results = {};
  for (const k of keys) {
    const pairs = [];
    for (const row of rows.filter(r => r[k] === factors[k][0])) {
      const other = rows.filter(s => s[k] === factors[k][1] && s.stop === row.stop &&
        s.nucleus === row.nucleus && keys.every(j => k === j || s[j] === row[j]));
      if (other.length !== 1) throw Error("Expected one matched condition");
      if ([row, other[0]].every(r => r.target && r.sm2)) pairs.push([row,other[0]]);
    }
    results[k] = { pairs: pairs.length,
      target: mean(pairs.map(([a,b]) => b.target-a.target)),
      sm2: mean(pairs.map(([a,b]) => b.sm2-a.sm2)) };
  }
  return results;
}

function main(work, stage) {
  const rows = panel(), file = join(work, "manifest.json");
  if (stage === "prepare") return writeFileSync(file, JSON.stringify(rows));
  if (stage !== "report" || digest(rows) !== digest(read(file))) throw Error("Unexpected context panel");
  const model = validate(read(new URL("vot-model.json", import.meta.url)));
  if (digest(model) !== "3d174d30c12f36f0a4b95efa91e7c7919ed786ba9413296e61ff2f56ee0eb5a9")
    throw Error("Unexpected timing settings");
  const cases = rows.map((row,i) => {
    const { key, target, grid: marks } = read(join(work,i+"-lag.json"));
    const { stop, nucleus, preceding, suffix, mark } = row;
    if (key !== digest(row) || marks.length !== grid.length) throw Error("Mismatched context row");
    const fixed = grid.findIndex(p => p.advance === model[stop].advance && p.delay === model[stop].delay);
    const chosen = adaptive(stop,marks);
    const lag = m => m?.lag ?? null;
    return { stop, nucleus, preceding, suffix, mark, target: lag(target), sm2: lag(marks[0]),
      fixed: lag(marks[fixed]), adaptive: lag(marks[chosen]), choice: grid[chosen] };
  });
  const by = key => Object.fromEntries([...new Set(cases.map(r => r[key]))]
    .map(v => [v,stats(cases.filter(r => r[key] === v))]));
  const summary = { run: process.env.GITHUB_RUN_ID, commit: process.env.GITHUB_SHA, manifest: digest(rows),
    model: digest(model), centers, combined: stats(cases), effects: effects(cases),
    stop: by("stop"), preceding: by("preceding"), suffix: by("suffix"), mark: by("mark") };
  writeFileSync(join(work,"out/vot-context.json"), JSON.stringify({ ...summary, cases }));
  console.log(JSON.stringify(summary));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  main(...process.argv.slice(2));
