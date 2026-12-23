import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { plan } from "../plan.mjs";
import { speech } from "../speech.mjs";
import { obstruents } from "./protect.mjs";

function check(text, symbols, kinds) {
  const { line, guesses } = speech(text);
  assert.deepEqual(guesses, []);
  const original = structuredClone(line);
  const spans = obstruents(line);
  assert.deepEqual(line, original);
  const phones = plan(line).phones.filter(p => "ptkbdɡʔhszʃʒfvθð".includes(p.symbol));
  assert.equal(phones.map(p => p.symbol).join(""), symbols);
  assert.deepEqual(spans.map(s => s[2]), kinds);
  assert.equal(spans.length, phones.length);
  for (const [i, [start, end]] of spans.entries()) {
    assert.equal(start, phones[i].start);
    assert.ok(Math.abs(end - phones[i].end) < 1e-12);
    assert.ok(end > start && (!i || start >= spans[i - 1][1]));
  }
  return spans;
}

const stop = ["closure", "burst"];
const affricate = [...stop, "fricative"];

test("connected speech preserves stops, releases, and frication on the original clock", () => {
  const spans = check("Please put the box on the table.", "ppzppttðbbkksðttbb",
    [...stop, "fricative", ...stop, ...stop, "fricative", ...stop, ...stop,
      "fricative", "fricative", ...stop, ...stop]);
  assert.equal(spans[0][0], .2);
  assert.equal(spans[0][1], spans[1][0]);
  assert.ok(spans[1][1] < spans[2][0]);
});

test("affricates keep all three parts and glottal closure has no release", () => {
  check("/ˈt͡ʃip/ /d͡ʒʌd͡ʒ/ /ʔɪɡ/.", "ttʃppddʒddʒʔɡɡ",
    [...affricate, ...stop, ...affricate, ...affricate, "closure", ...stop]);
});

test("all fricatives survive, while vowels, sonorants, and taps stay out", () => {
  check("/hi/ /siz/ /ʃiʒ/ /fiv/ /θið/.", "hszʃʒfvθð", Array(9).fill("fricative"));
  check("/lɑ/ /ɹi/ /wɪn/ /jæm/ /sɪŋ/ /ɾə/.", "s", ["fricative"]);
});

test("obstruents in a sung score with a hold and a rest are bypassed", () => {
  assert.deepEqual(obstruents([[60, .3, "stɑp"], [62, .4, "-"], [null, .1, ""], [64, .4, "θis"]]), []);
});

test("the timing command requires known words and a new file", t => {
  const folder = mkdtempSync(join(tmpdir(), "voxel-events-"));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  const run = (...args) => spawnSync(process.execPath,
    [fileURLToPath(new URL("protect.mjs", import.meta.url)), ...args], { encoding: "utf8" });
  const text = "Please put the box on the table.";
  const { line } = speech(text);
  const path = join(folder, "events.json");
  assert.equal(run(text, path).status, 0);
  const contents = readFileSync(path, "utf8");
  assert.deepEqual(JSON.parse(contents), {
    rate: 24000, samples: Math.round(plan(line).seconds * 24000), events: obstruents(line),
  });
  assert.match(run("/hi/.", path).stderr, /EEXIST/);
  assert.equal(readFileSync(path, "utf8"), contents);
  const other = join(folder, "other.json");
  assert.match(run("Zarpoom.", other).stderr, /Unverified pronunciations/);
  assert.match(run(text, other, path).stderr, /pinned CMUdict/);
  assert.equal(existsSync(other), false);
  if (process.env.CMUDICT)
    assert.equal(run("A short sentence.", other, process.env.CMUDICT).status, 0);
});
