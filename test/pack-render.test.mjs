import assert from "node:assert/strict";
import { copyFileSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

test("a pack retries a missing engine and shares the recovered renderer", async (t) => {
  const dir = mkdtempSync(join(tmpdir(), "voxel-pack-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "pack-render.mjs");
  copyFileSync(new URL("../pack-render.mjs", import.meta.url), path);
  const { renderPack } = await import(pathToFileURL(path));
  const weights = {};
  const take = () => renderPack("speech", weights, []);
  const missing = { code: "ERR_MODULE_NOT_FOUND" };
  await Promise.all([assert.rejects(take(), missing), assert.rejects(take(), missing)]);

  writeFileSync(join(dir, "speech-engine.mjs"), `
    export function createSpeechRenderer() {
      let calls = 0;
      return () => ++calls;
    }
  `);
  assert.deepEqual(await Promise.all([take(), take()]), [1, 2]);
  assert.equal(await take(), 3);
});
