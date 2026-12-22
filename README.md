# Voxel

Sing an English phrase from a short score. Voxel generates a glottal pulse, moves the resonances of a vocal tract, and shapes noise for breath and consonants. Audio runs locally at 24 kHz with no recordings, package install, or network access. An optional learned filter adjusts the vowel spectrum.

```sh
node serve.mjs
# Open http://127.0.0.1:8080 and press Play.
node sing.mjs '@76 F4:1.5 si G4:.5 - F4 lent D4:3 night' --out night.wav
node --test
```

Use Node 22 or later and a browser with AudioWorklet. The studio starts with four phrases of *Silent Night*. Change presets or move sliders while it plays. Editing the score stops playback. Save WAV renders from the beginning with the current settings. The CLI writes a new mono 16-bit PCM file and refuses to overwrite a take.

Voxel is an experimental singing synthesizer. Start with the dry voice and check whether you can hear each word without reading along. Expect synthetic vowels and uneven consonants. Human listening quality, accent control, and a perceptual improvement over other singers remain unverified.

## Listen to the learned filter

Choose **Held-out lyrics** in the studio. Play the same line with **Learned vowel filter** at 0 and 1, or move the slider during a sustained note.

```sh
node sing.mjs '@84 C4 light F4 - E4:2 home' --out dry.wav
node sing.mjs '@84 C4 light F4 - E4:2 home' --set '{"detail":1}' --out filtered.wav
```

The default is 0. The filter uses the vowel, adjacent consonants within the syllable, and pitch. Its 1,060 coefficients come from a [small experiment with synthetic Kokoro speech](training/README.md). The score controls the melody and timing. Playback uses Voxel’s own sound source.

## Write a take

```sh
node sing.mjs '@98 D4:1.5 sing F4:.5 me A4:2 home G4 - F4 -' \
  --voice hush --set '{"breath":0.36,"vibrato":19,"seed":42}' --out home.wav
```

- Write a tempo in beats per minute with `@98`. The default is 90. Pair each pitch from C2 through C6 with one syllable. Use `Bb4`, `F#4`, or a natural note. Durations follow the pitch in beats and default to one. A bar line separated by spaces is optional.
- `R:.5` rests for half a beat. `G4 -` carries the preceding vowel to G4. In “home” the singer saves the second vowel sound and the final /m/ for the last note.
- Pick words from [the small dictionary](score.mjs), split words like `si` and `lent`, or give one syllable in IPA such as `/naɪt/` with a supported nucleus. The default “home” is `/hoʊm/`. [The inventory](plan.mjs) accepts a single vowel or aɪ, eɪ, aʊ, oʊ, or ɔɪ. Write affricates as tʃ and dʒ.
- For a model, request a single score line and a preset. Supply unknown syllables in IPA. Express a changed rendition with a small JSON object. The controls are independent of the lyrics.

| Control | Range | Effect |
| --- | --- | --- |
| detail | 0 to 1 | Blend the learned vowel filter into the dry signal |
| breath | 0 to 1 | Mix aspiration into the source |
| effort | 0 to 1 | Adjust closure speed, brightness, and level |
| vibrato | 0 to 80 cents | Set maximum pitch excursion |
| pace | 3 to 8 Hz | Set vibrato rate |
| scale | 0.8 to 1.16 | Shift vocal tract resonances |
| glide | 0.005 to 0.2 s | Connect pitches, bounded by note length |

Start from `lyric`, `hush`, `bright`, or `low`. The integer seed controls timing of the oscillator variations and noise. A 200 ms lead reserves time for consonants before the first beat. If a score starts without enough lead, consonants can take up to one third of the first note. A note can last 40 ms to 12 s. A score can last ten minutes.

## Prepare English lyrics offline

Get [CMUdict](https://github.com/cmusphinx/cmudict) once if you need a larger American English vocabulary. Keep it outside the repository. Read its [license](https://github.com/cmusphinx/cmudict/blob/74790861f652b15e4ac49015a90074ad62a27690/LICENSE) before redistributing it.

```sh
curl -fL https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict -o ../cmudict.dict
echo '81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22  ../cmudict.dict' | shasum -a 256 -c -
node tools/english.mjs ../cmudict.dict 'Silent night, holy night'
# /saɪ/ /lənt/ /naɪt/ /hoʊ/ /li/ /naɪt/
node tools/english.mjs --json ../cmudict.dict 'read(2)'
```

Pair the resulting syllables with pitches. Inspect stress with `--json`. Choose alternate readings by number. The heuristic can split a word in the wrong place and leaves unknown names to the author. The renderer does not infer stress, context, or dialect.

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
