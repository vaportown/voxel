import assert from "node:assert/strict";
import { test } from "node:test";
import { createSign, generateKeyPairSync } from "node:crypto";
import { readFileSync } from "node:fs";
import { english, loadVoicePack } from "voxel/packs";
import { createVoxel } from "voxel/worklet";
import { speech } from "voxel/speech";
import { renderSpeech } from "voxel/cpu-speech";
import { renderSinging } from "voxel/singing";
import speechData from "../english-speech.mjs";
import singingData from "../english-singing.mjs";

const version = { id: "scene-a", revision: 7 };
const header = { ...version, format: "voxel-voice-v1", language: "en" };
const keyPair = () => generateKeyPairSync("ec", { namedCurve: "prime256v1" });
const keys = keyPair();
const spki = (k) => k.publicKey.export({ type: "spki", format: "der" });
const pin = { ...version, publicKey: spki(keys) };

// An independent writer using only ephemeral test keys. No key material
// or alternate voices are saved to disk.
function sign(payload) {
  const body = Buffer.from(payload);
  const signature = createSign("sha256").update(body).sign({
    key: keys.privateKey,
    dsaEncoding: "ieee-p1363",
  });
  return Buffer.concat([signature, body]);
}
function file(weights) {
  return sign(JSON.stringify({ ...header, ...weights }));
}

test("the same English data renders identically through either pack", async () => {
  const data = file({ speech: speechData, singing: singingData });
  const pending = loadVoicePack(data, pin);
  data.fill(0);
  const loaded = await pending;
  assert.ok(Object.isFrozen(loaded) && Object.isFrozen(loaded.modes));
  assert.deepEqual(loaded.modes, ["speech", "singing"]);
  assert.equal(loaded.language, "en");
  assert.equal(loaded.id, pin.id);
  assert.equal(loaded.revision, pin.revision);
  assert.ok(!JSON.stringify(loaded).includes("layers"));
  const voice = { seed: 20, lead: 0 };
  const { line } = speech("/hi/.");
  const song = [[61, 0.25, "si"]];
  for (const pack of [english, loaded]) {
    assert.deepEqual(
      await pack.renderSpeech(line, voice, "fd1"),
      renderSpeech(line, voice, "fd1"),
    );
    assert.deepEqual(
      await pack.renderSinging(song, voice),
      renderSinging(song, voice),
    );
  }
});

test("verify signatures and pins before trusting the data", async () => {
  const bytes = file({ singing: singingData });
  for (const i of [0, 64, bytes.length - 1]) {
    const damaged = Buffer.from(bytes);
    damaged[i] ^= 1;
    await assert.rejects(loadVoicePack(damaged, pin), /signature/);
  }
  await assert.rejects(loadVoicePack(bytes.subarray(0, 64), pin), /Truncated/);
  await assert.rejects(
    loadVoicePack(bytes, { ...pin, publicKey: spki(keyPair()) }),
    /signature/,
  );
  await assert.rejects(
    loadVoicePack(bytes, { ...pin, id: "scene-b" }),
    /ID or revision/,
  );
  await assert.rejects(
    loadVoicePack(bytes, { ...pin, revision: 8 }),
    /ID or revision/,
  );
  await assert.rejects(
    loadVoicePack(bytes, { publicKey: pin.publicKey }),
    /Pin/,
  );
  await assert.rejects(loadVoicePack(sign("{}"), pin), /Invalid Voxel/);
  await assert.rejects(
    loadVoicePack(file({ singing: singingData, executable: "x" }), pin),
    /Invalid Voxel/,
  );
});

test("streamed data is bounded independently of headers and failures never select English", async () => {
  const bytes = file({ singing: singingData });
  const pack = await loadVoicePack(
    new Response(
      new ReadableStream({
        start(c) {
          c.enqueue(bytes.subarray(0, 13));
          c.enqueue(bytes.subarray(13));
          c.close();
        },
      }),
    ),
    pin,
  );
  assert.deepEqual(pack.modes, ["singing"]);
  await assert.rejects(
    pack.renderSpeech(speech("Hi.").line),
    /does not support/,
  );
  await assert.rejects(
    loadVoicePack(new Response(bytes, { status: 403 }), pin),
    /403/,
  );
  let cancelled = false;
  const oversized = new Response(
    new ReadableStream({
      pull(c) {
        c.enqueue(new Uint8Array(1024 * 1024));
      },
      cancel() {
        cancelled = true;
      },
    }),
    { headers: { "Content-Length": "20" } },
  );
  await assert.rejects(loadVoicePack(oversized, pin), /exceeds/);
  assert.ok(cancelled);
  await assert.rejects(
    loadVoicePack(new Uint8Array(4 * 1024 * 1024 + 65), pin),
    /bounded/,
  );
  const scene = createVoxel({ sampleRate: 48000, audioWorklet: {} }, { pack });
  await assert.rejects(scene.prepare(speech("Hi.").line), /does not support/);
  await assert.rejects(
    scene.prepare([[64, 0.25, "u"]], { preset: "physical" }),
    /physical/,
  );
  await assert.rejects(
    scene.prepare([[64, 0.25, "u"]], { pack: { ...pack } }),
    /Use a Voxel/,
  );
  scene.close();
});

test("a pack changes the sound independently of other packs with the same name", async () => {
  const line = [[55, 0.3, "ɑ"]];
  const changed = structuredClone(singingData);
  changed.song.layers[2].b[8] += 0.5;
  const one = await loadVoicePack(file({ singing: singingData }), pin);
  const two = await loadVoicePack(
    new Response(file({ singing: changed })),
    pin,
  );
  const [a, b, c] = await Promise.all(
    [one, two, one].map((p) => p.renderSinging(line)),
  );
  assert.deepEqual(a, c);
  assert.notDeepEqual(a, b);
  assert.deepEqual(a, await english.renderSinging(line));
});

test("package distribution only lists explicit runtime files", () => {
  const root = new URL("../", import.meta.url);
  const manifest = JSON.parse(
    readFileSync(new URL("package.json", root), "utf8"),
  );
  assert.ok(manifest.private);
  for (const name of manifest.files) {
    assert.match(name, /^(?:cpu\/)?[a-z-]+(?:\.mjs|\.d\.mts)$/);
    assert.doesNotMatch(name, /training|research|private|secret|signing/);
    const js = readFileSync(new URL(name, root), "utf8");
    assert.doesNotMatch(
      js,
      /(?:from\s*|import\s*\(\s*)["'](?:node:|.*?\/training\/)/,
    );
    for (const [, spec] of js.matchAll(
      /(?:from\s*|(?:import|new URL)\s*\(\s*)["'](\.\.?\/[^"'?]+\.mjs)/g,
    )) {
      const file = new URL(spec, new URL(name, root)).href.slice(
        root.href.length,
      );
      assert.ok(manifest.files.includes(file), name + " needs " + file);
    }
  }
  for (const target of Object.values(manifest.exports))
    assert.ok(manifest.files.includes(target.slice(2)));
});

test(
  "reject a bad download without waiting for the app's cache branch",
  { timeout: 5000 },
  async (t) => {
    for (const status of [413, 200]) {
      const original = new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new Uint8Array(status === 413 ? 4 : 4194369));
          },
        }),
        { status },
      );
      const branch = original.clone();
      const cancel = () => {
        void original.body.cancel().catch(() => {});
      };
      t.signal.addEventListener("abort", cancel, { once: true });
      // A caller may keep the original stream untouched until verification
      // finishes. Cancelling a tee waits for the other reader too.
      try {
        await assert.rejects(
          loadVoicePack(branch, pin),
          status === 413 ? /413/ : /exceeds/,
        );
        assert.equal(original.bodyUsed, false);
      } finally {
        t.signal.removeEventListener("abort", cancel);
        await original.body.cancel();
      }
    }
  },
);
