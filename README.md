# Voxel

Speak English text or sing a phrase from a score. Voxel generates a glottal pulse, moves the resonances of a vocal tract, and shapes noise for breath and consonants. Audio runs locally at 24 kHz with no recordings, package install, or network access. A small model learned from synthetic speech times each syllable. Two optional filters shape the vowels.

```sh
node serve.mjs
# Open http://127.0.0.1:8080 and press Play.
node speak.mjs "Hello, world! Can you hear me?" --out hello.wav
node sing.mjs '@76 F4:1.5 si G4:.5 - F4 lent D4:3 night' --out night.wav
node --test
```

Use Node 22 or later and a browser with AudioWorklet. The studio opens in Speech. Switch to Singing to play *Silent Night*. Each mode keeps your draft and voice controls until you reload. Change presets or move sliders while it plays. Editing the text, score, or speech delivery stops playback. Save WAV renders from the beginning with the current settings. The CLI writes a new mono 16-bit PCM file and refuses to overwrite a take.

Voxel is an experimental voice synthesizer. Check whether you can hear each word without reading along. Expect synthetic vowels and uneven consonants. Human listening quality, accent control, and a perceptual improvement over other singers remain unverified.

## Speak English offline

```sh
node speak.mjs "Are you coming home?" --pitch 160 --speed 1.1 --expression 1.2 --out question.wav
node speak.mjs "Are you coming home." --pitch 160 --speed 1.1 --expression 1.2 --out statement.wav
```

Speech uses a 367-entry American English dictionary, a spelling fallback, and explicit IPA. The studio and CLI flag guessed words. Type one syllable at a time between slashes, such as `/hə/ /loʊ/`, to correct a reading. Use whole numbers from 0 to 99 or spell them out. For broader coverage, use **Load CMUdict** in the studio or add `--dictionary ../cmudict.dict` to the CLI after [downloading the dictionary](#prepare-english-lyrics-offline). The file stays on your machine.

Speed runs from 0.65 to 1.6 times the default rate. Pitch sets the center in Hz from 115 to 240. Expression scales the pitch contour from 0 (level) to 1.5. Commas add short pauses. Periods and most wh-questions end low. Other questions rise. Stress, accent, and these punctuation rules are approximations.

```js
import { speech } from './speech.mjs'
import { render, rate } from './singer.mjs'
const { line, guesses } = speech("Every voice can speak and sing.", { speed: 1.1 })
const samples = render(line) // Float32Array at rate Hz
```

The speech planner returns a score with an extra gesture per syllable. The gesture carries onset and coda durations, three pitch targets, and a level. Use the same block API as a song. Speech ignores musical vibrato and glide.

## Compare conversational speech

In Speech, choose **Held-out speech**. Select **Original** and press **Play**. Then select **Contextual** and press **Play**. Both use the same words, pitch targets, and voice. Listen to the consonants in “lock the garage” and the syllable lengths in “whistling again.”

```sh
node speak.mjs "Did you lock the garage?" --rhythm 0 --set '{"articulation":0}' --out original.wav
node speak.mjs "Did you lock the garage?" --rhythm 1 --set '{"articulation":1}' --out contextual.wav
```

- **Rhythm** blends between the original timing model and one trained on [64 conversational sentences](training/README.md#measure-conversational-speech). It uses syllable stress, position within a word, and nearby sounds to time the consonants and vowel. The slider runs from 0 to 1. Changing rhythm stops playback.
- **Articulation** changes how the mouth moves between sounds. Compare /ki/ with /ku/ to hear how a vowel changes the preceding release. Compare /ti/ with /sti/ to hear the change in breath after the stop. Move the slider during speech or singing. Note times stay fixed.

Both controls default to 1. Choose **Original** for 0 on both. The dictionary supplies the same pronunciations in both comparisons. Inspect the guesses when you compare a line of your own.

On 12 test sentences, the new timing reduced mean word duration error from 59 to 38 ms. An independent recognizer needed 40 word edits for 60 words with both controls enabled, down from 52. It needed two edits for Kokoro. [See the timing and recognition results](training/README.md#measure-conversational-speech) before using Voxel for narration.

## Listen to the learned filter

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
- Pick words from [the small dictionary](score.mjs), split words like `si` and `lent`, or give one syllable in IPA such as `/naɪt/` with a supported nucleus. The default “home” is `/hoʊm/`. [The inventory](plan.mjs) accepts a single vowel or aɪ, eɪ, aʊ, oʊ, or ɔɪ. Write affricates as tʃ and dʒ.
- For a model, request a single score line and a preset. Supply unknown syllables in IPA. Express a changed rendition with a small JSON object. The controls are independent of the lyrics.

| Control | Range | Effect |
| --- | --- | --- |
| detail | 0 to 1 | Blend the Kokoro-trained vowel filter into the dry signal |
| resonance | 0 to 1 | In singing, crossfade the result toward the VocalSet filter |
| articulation | 0 to 1 | Shape consonant releases and transitions into adjacent vowels |
| breath | 0 to 1 | Mix aspiration into the source |
| effort | 0 to 1 | Adjust closure speed, brightness, and level |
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

Pair the resulting syllables with pitches. Inspect stress with `--json`. Choose alternate readings by number. The heuristic can split a word in the wrong place and leaves unknown names to the author. The singing score leaves stress, context, and dialect to the author.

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
