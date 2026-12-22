# What to keep from speech synthesis

The musical score fixes pitch and duration. Spend the first experiments on how the mouth shapes the sound and where consonants land. Keep the singing engine playable with the network disconnected.

## One comparison across registers

[Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo, VocalSet: A Singing Voice Dataset](https://zenodo.org/records/1193957), release 1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original recording stays outside this repository. The numbers below are an analysis of the straight /a/ exercise by singer f6, compared with the Voxel open vowel /ɑ/. These are approximate vowel counterparts. VocalSet covers sustained vowels, scales, and techniques. It cannot supply an English pronunciation dictionary.

Use `FULL/female6/long_tones/straight/f6_long_straight_a.wav` from VocalSet.zip. The source file has SHA-256 `3df1274d60014e38960eb59b21ac4bb2b56613275ec52cfbe0f3ffd4772cde1b`.

```sh
ffmpeg -i f6_long_straight_a.wav -ac 1 -ar 24000 -f f32le f6.f32
node tools/compare.mjs f6.f32
```

For each tone, take six 100 ms Hann windows 200 ms apart, starting at 0.8, 3.2, and 5.6 seconds respectively. Search within 60 cents of 266, 529, and 719 Hz using energy in the first three harmonics. Project each window onto sines and cosines at integer multiples of the estimate. Normalize each magnitude by the combined magnitude of ten harmonics, then average the dB values across windows. The simulated tone starts at 200 ms with vibrato disabled. Analysis starts at 500 ms.

| Source | Mean F0 (Hz) | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f6 | 266.08 | -8 | -14 | -8 | -3 | -8 | -28 | -37 | -42 |
| Voxel | 265.95 | -10 | -13 | -5 | -3 | -16 | -27 | -34 | -36 |
| f6 | 530.69 | -6 | -1 | -18 | -38 | -35 | -28 | -21 | -23 |
| Voxel | 528.85 | -11 | 0 | -26 | -37 | -29 | -36 | -28 | -37 |
| f6 | 714.72 | 0 | -16 | -37 | -36 | -20 | -24 | -40 | -47 |
| Voxel | 718.79 | 0 | -13 | -27 | -25 | -25 | -29 | -37 | -39 |

The first design put the strongest partial at H3, H2, then H1. Raising the first resonance of /ɑ/ and changing the pulse shape moved the first peak to H4. The upper partials remain off by as much as 14 dB in this table. This is one tuning example. The same singer and windows informed the settings, so this cannot establish generalization. At high F0 only a few harmonics sample each resonance. Avoid inferring exact vocal tract geometry from these readings.

## Design choices

- **Physical model.** A Rosenberg-style opening and closing pulse drives a normalized scattering lattice. The design maps resonance targets to junction reflections using an all-pole polynomial. Each junction passes and reflects traveling energy. See [the acoustic tube model](https://doi.org/10.1371/journal.pone.0132193). The singer adds breath through the tract and local filtered turbulence for fricatives and releases. Nasals use different resonance targets and low-pass filtering. There is no separate nasal tube or coupled vocal-fold mechanics. The higher resonances and consonant spectra are hand tuned.
- **LOCALHOST.** The Kokoro bf_emma work informed timing. Put consonants before the beat, budget the previous coda with the next onset, shorten voiced releases, delay the diphthong until the final held pitch, and fade vibrato in. Try “light” C4 to F4, a rest, and “home” C4. The tests measure pitch, energy through the change, and silence. No Kokoro audio, identity, or weights enter the engine.
- **Carols.** The [npc.ing score](https://npc.ing/xmas/album/silent-night/score.json) supplies the same MIDI pitches, seconds, IPA, and holds for each part. Local import and planning covered 48 scores, 35,800 notes across four parts, and 3,976 holds. The browser reference uses [CHIMERA](https://github.com/jamesondh/chimera-vocal-synth) and the concert mix has a separate offline singer. Compare dry solo voices at the same pitch and level. The Puppet Choir description in the brief suggests keeping arrangement and sound generation independent. Its implementation was not independently verified.
- **Phonetics.** [CMUdict](https://github.com/cmusphinx/cmudict) provides alternate readings and stress. In the pinned file 135,158 of 135,166 entries had a vowel. All 334,210 resulting syllables passed the inventory parser. The eight vowelless entries need manual treatment. This measures syntax. Listen to reductions, stressed vowels, and consonant clusters before relying on the splits. [Misaki](https://github.com/hexgrad/misaki) is another candidate for English variants. [VoxHumana](https://github.com/JoeyStanley/VoxHumana) is useful for alignment and formant analysis. [The MIDI Pink Trombone modification](https://github.com/asmecher/voxhumana) is a separate synthesis project.
- **Small models.** [Ampixa’s ablation](https://ampixa.com/blog/26-435-numbers-how-small-a-neural-voice-can-get/) reports 4.23% word error for a 26,435-parameter speech model. At 8,979 parameters replacing the spectral envelope recovered most of the predicted naturalness loss. These are speech and proxy measurements. The phonemizer is separate. The [vowel filter study](training/README.md) uses Kokoro offline to teach a small linear model.

## From music to speech

[The timing and singing experiments](training/README.md) share the glottal source and vocal tract. Speech predicts the three parts of each syllable and applies a pitch contour. Singing keeps the note grid and can apply a second filter learned from held vowels. Neither model learns conversation, regional accents, or emotional delivery.

## Next listening test

For speech, collect unseen sentences with contrasting stress and questions alongside statements. For singing, use a familiar carol and unfamiliar lyrics, at low and high pitches. Randomize loudness-matched dry takes from Voxel and the current browser singer. Collect transcriptions without showing the text, preferences, and flags for unstable vowels, missing consonants, and pitch changes. Include a repeated take to gauge consistency.

For the next model, hold the musical controls fixed. Predict small changes in resonance frequencies, bandwidths, spectral tilt, and noise level from the adjacent phones, pitch, stress, note position, and effort. Compare the hand design, measured envelopes, and a tiny predictor on held-out singers and lines. Measure onset latency and missed audio deadlines alongside listener preference. Separate accent-specific pronunciations from timbre. A speech checkpoint needs evaluation on sustained high notes before it earns a place in the runtime.
