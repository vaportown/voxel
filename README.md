# Voxel

Speak English text or sing a phrase from a score. Voxel generates a glottal pulse, moves the resonances of a vocal tract, and shapes noise for breath and consonants. Speech uses models trained on synthetic speech to time syllables and shape the spectrum. Synthesis runs locally at 24 kHz without recordings. The studio and CLI need no package install or network access.

```sh
node speak.mjs 'Please bring two glasses of water.' --out water.wav
node sing.mjs '@76 F4:1.5 si G4:.5 - F4 lent D4:3 night' --out night.wav
node --test
node serve.mjs
# Open http://127.0.0.1:8080 and press Play.
```

Use Node 22 or later and a browser with AudioWorklet. The studio opens in Speech. Switch to Singing to play *Silent Night*. Each mode keeps your draft and voice controls until you reload. Change presets or move the sliders under **Voice** as you listen. Editing the text, score, speech delivery, or **Learned spectrum** stops playback. **Save WAV** renders from the beginning with the current settings. The CLI writes a new mono 16-bit PCM file and refuses to overwrite a take.

Voxel is experimental. Check whether you can hear each word without reading along. Expect synthetic vowels and uneven consonants. Listener comprehension, naturalness, and accent fidelity remain unverified.

## English speech benchmark results

The [Voxel editor](https://tune.build/voxel#speech-benchmark) uses the [TuneBuild SDK browser voice](https://github.com/vaportown/tunebuild/blob/598652c67016348de461a980a7013704c5590be0/vendor/voxel/cpu-speech.mjs). Its renderer differs from this repository’s CLI. The hybrids are private prototypes that combine Voxel timing with Kokoro’s speech encoder and waveform decoder.

The two synthetic speech tests on December 23, 2026, used different sentences. Compare voices within each table. The recognizer columns show word edits and error rates. Fewer edits mean a closer transcript. Higher UTMOS predicts better speech quality. No human listeners rated the clips.

### Browser voice and British English reference

The SDK voice, both hybrids, and native Kokoro read the same 96 sentences containing 620 words. The hybrids and Kokoro used the British English voice `bf_emma`.

| Voice | Whisper tiny.en | Wav2Vec2 | Mean UTMOS |
| --- | ---: | ---: | ---: |
| Voxel SDK | 34 (5.48%) | 105 (16.94%) | 2.981 |
| Hybrid, original pronunciation | 15 (2.42%) | 41 (6.61%) | 4.293 |
| Hybrid, revised pronunciation | 6 (0.97%) | 25 (4.03%) | 4.291 |
| Kokoro bf_emma | 3 (0.48%) | 21 (3.39%) | 4.317 |

Revising pronunciation reduced edits from both recognizers on each [48-sentence set](benchmarks/english-2026-12-23.json). The second set included ten cases of British linking r.

### American English prototypes

All three systems used `af_heart` on [96 sentences containing 590 words](benchmarks/english-us-2026-12-23.json). Both hybrids used American pronunciation and the same Voxel sentence durations. The control kept the earlier timing model. The adapted prototype used a timing model trained for American English. Kokoro set its own timing.

| Voice | Whisper tiny.en | Wav2Vec2 | Mean UTMOS |
| --- | ---: | ---: | ---: |
| Hybrid, timing control | 5 (0.85%) | 28 (4.75%) | 4.428 |
| Hybrid, adapted for American English | 6 (1.02%) | 26 (4.41%) | 4.472 |
| Kokoro af_heart | 5 (0.85%) | 24 (4.07%) | 4.471 |

For the adapted prototype versus native Kokoro, all three 95% confidence intervals included zero difference. The results establish neither an advantage nor equivalence.

<details>
<summary>How we measured speech</summary>

Each test used two sets of 48 sentences. Each set included 16 everyday lines, 16 game lines, and 16 lines with difficult sound transitions. We matched 24 kHz audio to a target of −26 dBFS active RMS. [Kokoro v1.0](https://huggingface.co/hexgrad/Kokoro-82M) used its own timing in both tests.

We compared [Whisper tiny.en](https://huggingface.co/openai/whisper-tiny.en) and [Wav2Vec2 base 960h](https://huggingface.co/facebook/wav2vec2-base-960h) transcripts with the input text after normalizing case and punctuation. We counted insertions, deletions, and substitutions, including spelling and word spacing differences. The rate divides total edits by the test’s word count. [UTMOS](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx) predicts ratings from audio. Each table averages those predictions across sentences.

We calculated differences before rounding and estimated 95% confidence intervals by resampling paired sentences 5,000 times within each set and category.

For `bf_emma`, the hybrids matched the SDK’s 214.8 seconds of speech. Native Kokoro totaled 275.7 seconds. Compared with the original hybrid, the revised hybrid had nine fewer Whisper edits (1 to 17 fewer). Wav2Vec2 had 16 fewer edits (9 to 24 fewer). The predicted quality difference was −0.002 (−0.009 to +0.004).

For `af_heart`, we subtracted native Kokoro’s scores from the adapted prototype’s scores. Differences were +1 Whisper edit (−3 to +5), +2 Wav2Vec2 edits (−9 to +12), and +0.002 UTMOS (−0.003 to +0.007).

The American English prototypes totaled 203.1 seconds and native Kokoro totaled 235.2 seconds. In a separate follow-up on 48 sentences (293 words), the adapted prototype had 2 Whisper edits, 17 Wav2Vec2 edits, and 4.459 mean UTMOS. Kokoro had 4, 22, and 4.470, respectively. One line failed the initial duration check. We changed how the prototype fits word endings and reran all 48 lines. We kept this result separate from the 96-sentence test.

These tests do not measure accent fidelity, listener preference, or singing quality.

</details>

## Play voices in a browser game

Install the local package with `npm install ../voxel` from a sibling app. Use HTTPS or localhost. Resume the game's audio context from a user gesture. Give each character its own panner and reuse one Voxel engine for the scene.

```js
import { createVoxel } from "voxel/worklet"
import { speech } from "voxel/speech"

const context = new AudioContext()
const scene = createVoxel(context, { workers: 2 })
const npc = new PannerNode(context, {
  panningModel: "HRTF", positionX: -1, positionZ: -2
})
npc.connect(context.destination)

async function speak(text, signal) {
  await context.resume()
  const { line } = speech(text)
  const take = await scene.prepare(line, { lead: 0, signal })
  take.node.connect(npc)
  take.start(context.currentTime + 0.05)
  return take
}
```

Call `take.phoneAt()?.ipa` on each animation frame. It follows the dry voice on the audio context clock and returns no symbol in a rest. `take.phones` includes start frames, exclusive end frames, and a burst flag. `take.sounds` gives `[startSeconds, endSeconds, ipa]` relative to `take.startTime`. Multiply the times by 1,000 for animation data in milliseconds. To plan before rendering, import `timeline` from `voxel/plan` and pass `timeline(line, { lead: 0, sampleRate: context.sampleRate })`.

Abort the signal to cancel preparation. If a module fails to download, `prepare` rejects. Call it again on the same scene to retry. First check that you did not abort the signal or close the scene yourself, because all three can reject with an `AbortError`. Once connected, interrupt with `take.stop()` or schedule an end with `take.stop(when)`. Each take plays once. Await `take.ended` for cleanup. Listen for `processorerror` on `take.node` to detect playback failures. Call `scene.close()` when leaving the scene. The app owns the context and panners.

### Start four singers together

Pass an album score with absolute note times in seconds. Each note contains the start, duration, four MIDI pitches in soprano to bass order, and a sung IPA syllable. Use `"-"` to hold a vowel. The adapter preserves rests and round entries. It sets the lead to zero because album times include the pickup.

```js
import { fromAlbum } from "voxel/album"

const score = { phrases: [{ notes: [
  [0.2, 0.5, 72, 67, 60, 48, "sɪŋ"],
  [0.7, 0.7, 74, 69, 62, 50, "hoʊm"]
] }] }
const choir = await Promise.all(fromAlbum(score).map(({ line, lead, part }) =>
  scene.prepare(line, { lead, voice: { seed: part + 1 } })
))
const bus = new GainNode(context, { gain: 0.25 })
bus.connect(context.destination)
for (const take of choir) take.node.connect(bus)
const downbeat = context.currentTime + 0.1
for (const take of choir) take.start(downbeat)
```

### Choose a renderer

Preparation renders the whole line in a module worker at 24 kHz, then resamples it to the context rate. The AudioWorklet plays one dry mono channel. Prepare lines ahead of the cue. Long scores need memory for the full waveform of each part. Set `workers` from 1 to 4 to limit concurrent synthesis. Prepared voices can all play at once.

| Input | Default | Other values for `preset` |
| --- | --- | --- |
| English speech | `sm2` | `fd1` adds the joint filter. It reduced recognition errors and lowered predicted quality in the [comparison](training/README.md). |
| Singing | `fullDepth` | `lowNotch` limits pitch correction to higher notes. `studio` uses the built-in English voice to shape consonant releases and sustained vowels. |
| Either | | `physical` skips the spectral models for faster preparation. |

Split `sm2` and `fd1` speech into takes of at most 30 seconds including the lead. The default lead is 0.2 seconds. For offline PCM, use `await renderSpeech(line, voice, preset)` from `voxel/speech` or synchronous `renderSinging(line, voice, preset)` from `voxel/singing`. Both return mono 24 kHz `Float32Array` data. The synchronous speech renderer in `voxel/cpu-speech` imports the weights immediately. The studio and CLI use their own streaming defaults.

Use `scene.prepare(line, { preset: "studio" })` for a sung phrase of up to 30 seconds, including the lead and rests. For synchronous CPU rendering in Node or a browser worker, call the same renderer directly.

```js
import { renderStudioSinging } from "voxel/studio-singing"

const line = [[62, 0.45, "mɪst"], [64, 0.55, "ɹaɪz"]]
const samples = renderStudioSinging(line, { lead: 0.1, seed: 37 })
console.log(samples.length) // 26400 at 24 kHz
```

Studio combines the sung pitch and energy model with the English speech networks every 10 ms. The synthesis follows the oscillator through glides, shapes breath from the predicted vowel spectrum, and matches bursts and fricatives to the nearby vowel. The built-in English pack also accepts `await english.renderSinging(line, {}, "studio")`. Custom packs keep their own renderers.

With Vite, set `worker: { format: "es" }` to split the worker's speech and singing downloads. If your build copies modules as assets, pass same-origin `processorURL` and `workerURL` to `createVoxel`. Copy the package's module tree alongside the worker. For a browser check from the source tree, install Playwright Core and its Chromium and WebKit builds, then run `node tools/browser-smoke.mjs`. It inspects eight in-memory channels at 44.1 and 48 kHz.

### Load a voice pack

Use the included English voice offline or select a signed `.vxp` file per character. Both support the same calls. This example takes a public key from your trusted application build and a download location from your asset catalog.

```js
import { english, loadVoicePack } from "voxel/packs"
import { speech } from "voxel/speech"

async function compare(url, publicKey) {
  const pack = await loadVoicePack(await fetch(url), {
    id: "english-demo", revision: 1, publicKey
  })
  const { line } = speech("Can you hear me?")
  return Promise.all([english, pack].map(p => p.renderSpeech(line)))
}
```

For game audio, pass the returned handle to `scene.prepare(line, { pack })`. Set a scene default with `createVoxel(context, { pack })` and switch back with `{ pack: english }`. Each worker reuses the last voice for consecutive takes in the same mode. You can also call `await pack.renderSinging(line, voice, preset)` for 24 kHz mono PCM. Inspect `pack.modes` before selecting a speech-only or singing-only voice. A missing mode or a failed verification raises an error. The physical preset uses no pack.

`loadVoicePack` accepts a successful fetch response, a `Uint8Array`, or an `ArrayBuffer`. Pin the expected ID, revision, and DER-encoded SPKI public key independently of the download. Use Web Crypto on HTTPS, localhost, or Node 22 or later. A v1 file starts with a 64-byte ECDSA P-256 signature in raw format over the remaining bytes, using SHA-256. The [decoder](pack-format.mjs) accepts up to 4 MiB of UTF-8 JSON with the format `voxel-voice-v1`, an ID, a positive revision, a language tag, and one or both acoustic models. The runtime checks the signature before parsing and executes no downloaded code. It stores no payment details and makes no license requests.

A pack supplies weights for the current acoustic models. Its language tag describes the voice. Text planning uses English, and scores must use the supported IPA inventory. The public package includes the runtime and English models under the [repository license](LICENSE). Historical experiments remain available in the source checkout. Keep future training pipelines, unreleased voices, and licensed bundles outside this repository.

## Speak English offline

In Speech, choose **Water glasses** and press **Play**. Turn off **Learned spectrum** and play it again. The CLI makes the same comparison with `--no-contour`. Both takes use the same pronunciations, timing, pitch targets, and vowel filter.

```sh
node speak.mjs 'Please bring two glasses of water.' --out spectrum.wav
node speak.mjs 'Please bring two glasses of water.' --no-contour --out baseline.wav
```

**Learned spectrum** is on by default for speech. Every 10 ms, the default 32,824-parameter Classic model predicts levels in 40 frequency bands from the planned sounds and their timing. A [streaming filter](trajectory.mjs) shapes Voxel’s signal with up to 30 ms of audio lookahead. Singing uses it on request. Turn the filter off to hear the physical source alone.

The model learned from 240 synthetic Kokoro sentences. It uses neighboring sounds and the release of each stop consonant. On [16 fresh sentences](training/novel.json) totaling 85 words, Wav2Vec2 word edits fell from 30 to 13 and Whisper tiny.en edits fell from 10 to 2 compared with the 64-sentence model. The [comparison](training/README.md#compare-consonant-context-and-sung-lyrics) used dictionary pronunciations throughout.

### Compare consonant transitions

In Speech, select **Consonant transitions**. Leave **Learned spectrum** on and switch **Speech model** between **Classic** and **Contacts**. Listen for the /p/ in “puppy” and the final /st/ in “toast.”

```sh
node speak.mjs 'The puppy took my toast. Please pass the soup.' --model contacts --out contacts-example.wav
```

Contacts learns from 410 synthetic utterances, including consonant clusters and pairs such as /p/ and /b/ before and after different vowels. It changes the spectrum and keeps the same pitch, timing, and sound source as Classic. [Compare both models on 96 sentences](training/README.md#train-consonant-transitions) or build an offline blind listening test with Node 22 and Python 3.11.

```sh
python3 training/pack_comparison.py contacts.html
```

### Direct voice quality

Select **Source** under **Speech model** to try [iterative band correction](training/README.md#compare-speech-rendering-methods). It uses the same weights and score as Contacts. In **Voice**, press **Play /ɑ/**. Move one slider at a time, then press **Reset first four** to restore Lyric’s values. Try the **Sustained vowels** example to hear how a change carries across /ɑ/, /i/, and /u/. The preview leaves your text or score untouched.

```sh
node speak.mjs 'Can you hear my voice?' --model source \
  --set '{"breath":0.75,"effort":0.4,"roughness":0.35,"scale":0.94}' --out voice-example.wav
node sing.mjs '@108 D4 sing E4 me F4:2 home' --sung \
  --set '{"curves":{"breath":[[0,0.24],[2,0.24],[3,0.92]],"effort":[[0,0.56],[2,0.78],[3,0.24]],"scale":[[0,1.045],[2,1.045],[3,0.92]],"roughness":[[0,0],[2,0.12],[2.5,0.58],[3,0.12]]}}' \
  --out vocal-curve.wav
```

The sung take adds roughness halfway through “home,” shifts its resonances down, and ends with more breath and less effort. Roughness alternates stronger and weaker glottal pulses. High values can change perceived pitch even when note targets stay fixed.

With **Learned spectrum** on, Breath adds turbulent air, Effort changes the spectral slope, and Formants shifts the vowel resonances. The controls are set separately. Moving one can change several audible qualities.

[Check all four controls automatically](training/README.md#choose-a-training-batch-without-listening-to-clips) with `node training/auto-listen.mjs`. It scores 64 acoustic changes across speech and singing.

Make an offline blind listening test with `node training/quality-listen.mjs voice-test.html`. Open the file to compare four speech pairs and four singing pairs. Only one control changes per pair. The page reveals the changes after all eight answers and keeps your answers in memory until restart or close.

### Set pronunciation and delivery

```sh
node speak.mjs "Are you coming home?" --pitch 160 --speed 1.1 --expression 1.2 --out question.wav
node speak.mjs "Are you coming home." --pitch 160 --speed 1.1 --expression 1.2 --out statement.wav
```

Speech accepts up to 10,000 characters and ten minutes of planned audio. It uses a small American English dictionary, a spelling fallback, and explicit IPA. The studio and CLI flag guessed words. Write a pronunciation between slashes, such as `/hə.ˈloʊ/`, to correct a reading. Use whole numbers from 0 to 99 or spell them out. For broader coverage, use **Load CMUdict** in the studio or add `--dictionary ../cmudict.dict` to the CLI after [downloading the dictionary](#prepare-english-lyrics-offline). The file stays on your machine.

Speed runs from 0.65 to 1.6 times the default rate. Pitch sets the center from 115 to 240 Hz and defaults to 175 Hz. Expression scales the pitch contour from 0 (level) to 1.5. Speed and expression default to 1. Commas add short pauses. Periods and most wh-questions end low. Other questions rise. Choose **Intonation** or pass `--intonation auto`, `rise`, `fall`, `level`, or `fall-rise`. Automatic uses punctuation. Level holds pitch throughout. The other settings change the ending of each sentence. You can pass the same value as `intonation` to `speech()`. Intonation changes pitch. Choose pronunciation separately.

### Fit a line to a time slot

Select **Coming home**, set **Duration in seconds** to 2.4, and choose **Hold and soften** under **Last syllable**. Play it, then choose **Original** at the same duration. Clear the duration to use the planner’s timing.

```sh
node speak.mjs 'Are you coming home?' --plan
node speak.mjs 'Are you coming home?' --seconds 2.4 --weights '{"4":2}' \
  --set '{"curves":{"breath":[[4,0.24],[5,0.772]],"effort":[[4,0.56],[5,0.14]]}}' \
  --out directed.wav
```

Use `--plan` to get JSON with the sample rate, frame count, guesses, and syllables in playback order. Each syllable has a zero-based index, IPA, start frame, and exclusive end frame. No WAV is written. Here “home” is syllable 4. The second command gives that vowel twice its usual weight while fitting the whole take to 57,600 samples.

`--seconds` includes the lead and pauses. [Retiming](retime.mjs) changes the vowel lengths before synthesis. It keeps consonant lengths, pauses, and pitch targets. Each vowel gets at least 40 ms or its original length if shorter. The planner rejects targets outside the feasible range. With `--weights` alone, the total duration stays fixed. Unlisted syllables have weight 1. Use 0 to lock a syllable.

Breath, effort, formant scale, and roughness curves work in speech and singing. Each point is `[syllable position, value]`. Use values from 0 to 1 for breath, effort, and roughness and from 0.8 to 1.16 for scale. Position 4.5 is halfway through syllable 4, even after timing edits. Rests hold the value and tied notes count as one syllable. The voice interpolates linearly between points and holds the endpoint values outside them. A live `set` takes over the named control. In the studio, changing Breath, Effort, or the voice preset while softening the ending stops playback so you can restart with the new curve.

```js
import { speech } from './speech.mjs'
import { retime } from './retime.mjs'
import { renderVoice } from './voice.mjs'

const { line } = speech('Are you coming home?')
const fitted = retime(line, 2.4, { weights: { 4: 2 } })
const curves = { breath: [[4, 0.24], [5, 0.772]], effort: [[4, 0.56], [5, 0.14]] }
const audio = renderVoice(fitted, { curves })
```

To measure local rendering, run `node training/speed.mjs`. It prints median warm time from text to the first 128-frame block with a nonzero sample and full rendering speed for Classic, Contacts, and Source. All three use the same text, omit the 0.2 s lead, and exclude imports, speaker buffering, and device playback. The first nonzero sample can precede the first audible word.

### Try learned phrasing

```sh
node speak.mjs "Are you coming home?" --delivery full --out phrasing.wav
```

Choose **Phrasing** in Speech or pass `delivery` to `speech()`. The default `classic` keeps the rule-based pitch and contextual timing. Use `pitch` or `timing` to change one, `full` to change both, or `half` to blend both halfway with Classic. The model learns phrase shape and syllable timing from 240 synthetic sentences.

Learned pitch uses **Automatic** intonation. Manual intonation overrides it. Commas keep the continuation contour. **Pitch** sets the center and **Expression** scales the movement. **Rhythm** controls the timing blend, so 0 bypasses learned timing. Singing follows your score.

Learned pitch can give a question a falling ending. Select **Rise** when you need a specific ending. For the [comparison with Kokoro](training/README.md#compare-speech-with-kokoro), try `--delivery timing`. On 235 test words, Whisper tiny.en made two fewer word edits than with Classic and Wav2Vec2 made two more.

### Adjust spectral contrast

```sh
node speak.mjs "Are you coming home?" --delivery full --clarity combined --out contrast.wav
```

Turn on **Learned spectrum** in Speech. Under **Speech model**, choose an option in **Classic with spectral contrast**. **Resonances** sharpens peaks in the predicted spectrum. **Attacks** emphasizes changes over time. **Both** combines them. The CLI accepts `--clarity formants`, `attacks`, `combined`, or `off` (default). The controls limit changes to 5 dB per band and add no audio lookahead.

### Compare with Kokoro

This earlier test uses 658 words and different voices. The [English speech benchmark](#english-speech-benchmark-results) covers the 620-word SDK comparison and the 590-word American English test.

Open the [blind listening test instructions](training/README.md#listen-blind) to compare eight matched pairs offline. Only the comparison page contains the generated reference clips. Compare [Classic and Contacts](training/README.md#train-consonant-transitions) and [Source](training/README.md#compare-speech-rendering-methods) on the same 96 sentences and 658 words. Lower word edit counts mean closer transcriptions.

| Recognizer | Classic | Contacts | Source | Kokoro bf_emma |
| --- | ---: | ---: | ---: | ---: |
| Wav2Vec2 | 95 | 93 | 84 | 37 |
| Whisper tiny.en | 42 | 28 | 27 | 13 |

Whisper’s one-edit difference between Contacts and Source is inconclusive. These tests use familiar dictionary words. They measure transcription and leave naturalness and singing quality open.

### Choose a pronunciation

Select the **Pronunciation** example. Switch between **Dictionary**, **US English**, and **British English** below the editor. Watch the IPA labels on the pitch plot. Speech and singing keep separate choices.

```sh
node speak.mjs 'Water is better. My dog is at the park.' --accent us --out taps.wav
node speak.mjs 'Water is better. My dog is at the park.' --accent gb --out park.wav
node sing.mjs '@90 G3 let A3 it B3 be C4 star D4 - C4 is B3 on G3:2 earth' --accent gb --sung --out earth.wav
```

Pass `{ accent: "default" }`, `{ accent: "us" }`, or `{ accent: "gb" }` to `speech` or `parseScore`. The [pronunciation rules](accents.mjs) approximate a few English patterns. They leave explicit IPA untouched. Album files supply their own IPA and cannot take `--accent`.

- **Dictionary** uses the original pronunciation and is the default.
- **US English** taps eligible /t/ and /d/ before an unstressed vowel, as in “water” or “let it.” It nasalizes single vowels before /m n ŋ/ in the same syllable.
- **British English** drops many final r sounds, keeps a linking r before a vowel, and changes selected vowels. Compare “star” alone with “star is” or try “world,” “dog,” and “last.”

These rules use speech stress and a short list of weak words in songs. They preserve the note grid. The spelling fallback can produce an incorrect pronunciation before the rules run. Use IPA for dialect details, names, and exceptions. The presets change pronunciation only. They cannot reproduce an individual speaker or emotional delivery.

### Hear an English IPA sound

Open **Listen to IPA sounds** below the editor. Click a symbol to hear your voice settings in Speech or on C4 in Singing. Switch **Consonant position** to compare the start of /tʃɑ/ with the end of /ɑtʃ/. Choose **Nasalize vowels** to hear the same vowels with nasal resonance. A preview stops the current take and keeps the draft.

```sh
node speak.mjs '/hə.ˈloʊ/ /ˌɪn.tə.ˈneɪ.ʃən/.' --intonation fall-rise --out hello.wav
node sing.mjs '@96 C4 /t͡ʃɛə/ D4 - F4 /d͡ʒɔɪ/' --sung --out pair.wav
```

| Sound | Supported IPA |
| --- | --- |
| Single vowels | i ɪ e ɛ æ a ɑ ɒ ɔ o ʊ u ʌ ə ɜ ɝ ɚ |
| Diphthongs | aɪ eɪ aʊ oʊ ɔɪ ɪə ɛə ʊə |
| Stops, tap, and affricates | p b t d k ɡ ʔ ɾ tʃ dʒ |
| Fricatives | f v θ ð s z ʃ ʒ h |
| Nasals and approximants | m n ŋ l ɹ w j |
| Syllabic consonants | n̩ m̩ l̩ ŋ̍ |

In speech, dots divide syllables in one word. Mark primary stress with ˈ and secondary stress with ˌ. With a stress mark present, the other syllables in that word are unstressed. A stress mark can start a syllable without a dot, as in `/həˈloʊ/`. Write ˑ or ː after a vowel to multiply its duration by 1.25 or 1.5. Singing takes one syllable per note and uses the score for duration and pitch.

[The parser](plan.mjs) accepts t͡ʃ and d͡ʒ with or without the tie bar. It reads g as ɡ, r as ɹ, ɜɹ and ɜ˞ as ɝ, ə˞ as ɚ, əʊ as oʊ, and eə as ɛə. These spellings share sounds. The inventory covers an English subset of IPA. For other phonetic symbols, see the [IPA chart](https://www.internationalphoneticassociation.org/content/ipa-chart). [Check training coverage and render each sound](training/README.md#check-english-sound-coverage).

Compare `/ˈwɔ.ɾɚ/` with `/ˈwɔ.tɚ/` and `/bɜːd/` with `/bɝd/`. In `/ˈbʌ.ʔn̩/`, a glottal stop leads into a syllabic /n/. The consonant carries the pitch without an extra vowel. Write a tilde on a vowel, as in `/ɑ̃/` or `/ãɪ/`, to nasalize the whole nucleus. In Singing, try `C4 /ʔn̩/ E4 -`.

### Compare words by ear

Run `node serve.mjs`, then open [Listening lab](http://127.0.0.1:8080/listen.html) from **Try the listening test**. Pick **Core words** for pairs like “ship” and “sheep” or **New gestures** for isolated IPA. Choose Speech or Singing and a filter. Singing offers C4 and G4.

Press **Play**, then choose the sound you hear. A round plays one side of each of 12 pairs. To compare two voices, restart with the same seed and sound set before reviewing answers. The seed repeats the choices and targets. After both rounds, expand **Review answers by contrast** to replay either sound. Repetition can affect your answers.

**Save JSON** writes settings, targets, answers, and replay counts for completed rounds. Results stay in the tab until you leave or reload. [The automated comparison](training/README.md#compare-minimal-pairs) scores both sides separately.

### Stream or render speech

```js
import { speech } from './speech.mjs'
import { createVoice, renderVoice } from './voice.mjs'
const { line, guesses } = speech("Every voice can speak and sing.", { speed: 1.1 })
const voice = createVoice(line)
const block = new Float32Array(128)
const count = voice.read(block)
const samples = renderVoice(line) // Full take at 24 kHz
const contacts = renderVoice(line, {}, "contacts") // Speech only
const baseline = renderVoice(line, {}, false) // Bypass Learned spectrum
```

The speech planner returns a score with onset and coda durations, three pitch targets, and a level for each syllable. Speech ignores musical vibrato and glide. Call `read(block)` until it returns zero, or use `renderVoice` to get the whole take as a `Float32Array`.

Both functions accept voice settings as the second argument. Omit the third argument to enable **Learned spectrum** for speech only. Pass `false` to bypass it. Pass `"contacts"` or `"source"` for the other speech models. For speech, pass `"formants"`, `"attacks"`, or `"combined"` for spectral contrast. Pass `true` for the speech model in either mode or `"sung"` for the singing model on a score. The lower-level `Singer` and `render` exports from [singer.mjs](singer.mjs) always bypass this filter.

## Compare conversational speech

In Speech, turn off **Learned spectrum** and choose **Held-out speech**. Select **Original** and press **Play**. Then select **Contextual** and press **Play**. Both use the same words, pitch targets, and voice. Listen to the consonants in “lock the garage” and the syllable lengths in “whistling again.”

```sh
node speak.mjs "Did you lock the garage?" --no-contour --rhythm 0 --set '{"articulation":0}' --out original.wav
node speak.mjs "Did you lock the garage?" --no-contour --rhythm 1 --set '{"articulation":1}' --out contextual.wav
```

- **Rhythm** blends between the original timing model and one trained on [64 conversational sentences](training/README.md#measure-conversational-speech). It uses syllable stress, position within a word, and nearby sounds to time the consonants and vowel. The slider runs from 0 to 1. Changing rhythm stops playback.
- **Articulation** changes how the mouth moves between sounds. Compare /ki/ with /ku/ to hear how a vowel changes the preceding release. Compare /ti/ with /sti/ to hear the change in breath after the stop. Move the slider during speech or singing. Note times stay fixed.

Both controls default to 1. Choose **Original** for 0 on both. **Contextual** restores both to 1. Neither button changes **Learned spectrum**. Inspect the guesses when you compare a line of your own.

In a [separate timing experiment](training/README.md#measure-conversational-speech) on 12 sentences, contextual timing reduced mean absolute word duration error against Kokoro from 59 to 38 ms.

## Shape sung consonants

In Singing, choose **Can you hear me sing?** and press **Play**. Under **Learned spectrum**, choose **Speech model**, then **Singing model**. Listen for the start of “can” and the held vowel in “sing.” Speech and singing remember their settings separately.

```sh
score='@108 G3:.5 can A3:.5 you D4 hear C4 me B3 sing G3:2 -'
node sing.mjs "$score" --out song.wav
node sing.mjs "$score" --contour --out lyrics.wav
node sing.mjs "$score" --sung --out sustained.wav
```

**Speech model** (`--contour`) uses the planned sung sounds and keeps the note lengths and pitch controls. It shapes consonants and the first and last 90 ms of each vowel. Over the next 180 ms from each edge it fades toward the original singer. Long vowels retain their original sound in the center, even across a tied note. The model learned from speech. Leave it off to hear the singer alone.

On the same 85 words set to a melody, the speech model reduced word edits from 65 to 54 for Wav2Vec2 and from 67 to 8 for Whisper tiny.en. The large difference between recognizers makes a listening test particularly useful. [Render both comparisons](training/README.md#compare-consonant-context-and-sung-lyrics) to hear each pair at matched volume.

**Singing model** (`--sung`) predicts 40 frequency bands every 10 ms through the entire vowel. It uses the target note, duration, and ties. We trained it on retimed synthetic speech and [measured VocalSet vowels](training/README.md#compare-singing-across-pitch-and-note-length). Both recognizers made fewer word errors on high, long notes than with the speech model. Whisper made more errors in the lower register. **Off** remains the default for singing.

## Compare vowel filters

In Singing, choose **Held-out lyrics** in the studio. Play the same line with **Learned vowel filter** at 0 and 1, or move the slider during a sustained note.

```sh
node sing.mjs '@84 C4 light F4 - E4:2 home' --out dry.wav
node sing.mjs '@84 C4 light F4 - E4:2 home' --set '{"detail":1}' --out filtered.wav
```

Learned vowel filter defaults to 1 in Speech and 0 in Singing. The filter uses the vowel, adjacent consonants within the syllable, and pitch. Its 1,060 coefficients come from a [small experiment with synthetic Kokoro speech](training/README.md). The score controls the melody and timing. Playback uses Voxel’s own sound source.

In Singing, select **Vowel arpeggio** and **Try measured vibrato and vowels**. Play the arpeggio, then vary **Sung vowels** while holding the vibrato settings fixed. This second filter blends from the current sound at 0 to the singing profile at 1.

```sh
node sing.mjs '@100 C4 ah E4 - G4:2 - E4 - C4:2 -' --set '{"resonance":1,"vibrato":56,"pace":5.05}' --out vowels.wav
```

The [singing profile and vibrato settings](training/README.md#measure-a-singing-voice) come from measurements of [VocalSet 1.0](https://zenodo.org/records/1193957) by Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The profile reduced average spectral error from 7.41 to 4.97 dB on 30 vowel windows from one held-out singer. This comparison leaves consonants and listener preference untested.

## Write a take

```sh
node sing.mjs '@98 D4:1.5 sing F4:.5 me A4:2 home G4 - F4 -' \
  --voice hush --set '{"breath":0.36,"vibrato":19,"seed":42}' --out home.wav
```

- Write a tempo in beats per minute with `@98`. The default is 90. Pair each pitch from C2 through C6 with one syllable. Use `Bb4`, `F#4`, or a natural note. Durations follow the pitch in beats and default to one. A bar line separated by spaces is optional.
- `R:.5` rests for half a beat. `G4 -` carries the preceding vowel to G4. In “home” the singer saves the second vowel sound and the final /m/ for the last note.
- Pick words from [the small dictionary](score.mjs), split words like `si` and `lent`, or give one syllable in IPA such as `/naɪt/` with a supported nucleus. The default “home” is `/hoʊm/`. Use one [vowel, diphthong, or syllabic consonant](#hear-an-english-ipa-sound) per syllable.
- For a model, request a single score line and a preset. Supply unknown syllables in IPA. Express a changed rendition with a small JSON object. The controls are independent of the lyrics.

| Control | Range | Effect |
| --- | --- | --- |
| detail | 0 to 1 | Blend the Kokoro-trained vowel filter into the dry signal |
| resonance | 0 to 1 | In singing, crossfade the result toward the VocalSet filter |
| articulation | 0 to 1 | Shape consonant releases and transitions into adjacent vowels |
| breath | 0 to 1 | Mix aspiration into the source |
| effort | 0 to 1 | Adjust closure speed, brightness, and level |
| roughness | 0 to 1 | Alternate glottal pulse strength |
| vibrato | 0 to 80 cents | Set maximum pitch excursion |
| pace | 3 to 8 Hz | Set vibrato rate |
| scale | 0.8 to 1.16 | Shift vocal tract resonances |
| glide | 0.005 to 0.2 s | Connect pitches, bounded by note length |

Start from `lyric`, `hush`, `bright`, or `low`. The integer seed controls timing of the oscillator variations and noise. In singing, a 200 ms lead reserves time for consonants before the first beat. If a score starts without enough lead, consonants can take up to one third of the first note. A note can last 40 ms to 12 s. A score can last ten minutes.

## Prepare English lyrics offline

Get [CMUdict](https://github.com/cmusphinx/cmudict) once if you need a larger American English vocabulary. Keep it outside the repository. Read its [license](https://github.com/cmusphinx/cmudict/blob/74790861f652b15e4ac49015a90074ad62a27690/LICENSE) before redistributing it.

```sh
curl -fL https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict -o ../cmudict.dict
echo '81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22  ../cmudict.dict' | shasum -a 256 -c -
node tools/english.mjs ../cmudict.dict 'Silent night, holy night'
# /saɪ/ /lənt/ /naɪt/ /hoʊ/ /li/ /naɪt/
node tools/english.mjs --json ../cmudict.dict 'read(2)'
```

Pair the resulting syllables with pitches. Inspect stress with `--json`. Choose alternate readings by number. The heuristic can split a word in the wrong place and leaves unknown names to the author. Explicit IPA in a score takes precedence over the pronunciation setting.

## Drive the singer

```js
import { Singer, presets, rate } from './singer.mjs'
const singer = new Singer([[60, .55, 'laɪt'], [65, .85, '-'], [null, .72, ''], [60, 1.5, 'hoʊm']], presets.lyric)
const block = new Float32Array(128)
singer.read(block) // number of valid samples, zero at the end
singer.set({ effort: .7 }) // smooth the change during the following blocks
```

Call `read` again for each block at `rate` Hz. Each singer owns its clock, noise, and filter history. Use separate instances for multiple parts. [The worklet](player.mjs) shows playback. [The planner](plan.mjs) exposes timed notes and phones for animation.

To sing a part of the [npc.ing Christmas score](https://npc.ing/xmas/album/silent-night/score.json), use a local copy. The adapter preserves absolute time, including rests, and sets lead to zero. Part numbers 0 to 3 select soprano, alto, tenor, and bass. The arrangement and concert audio stay separate.

```sh
node sing.mjs --album score.json --part 0 --out soprano.wav
```

See [the comparison and listening plan](RESEARCH.md) for the VocalSet study, model limits, and next experiments.

## License

Voxel is source-available under [FSL-1.1-MIT](LICENSE). Each version becomes available under MIT two years after its release. External datasets, dictionaries, and models have their own terms.
